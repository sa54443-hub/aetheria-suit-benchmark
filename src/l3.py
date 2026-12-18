"""Run an isolated L3 reproduction. No Aetheria source dependencies."""

import hashlib
import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def must(b, t):
    if not b:
        raise ValueError(t)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, value):
    with path.open("x", encoding="utf8", newline="\n") as f:
        if isinstance(value, list):
            for row in value:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        else:
            json.dump(value, f, indent=2, sort_keys=True)


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_text("utf8").splitlines()]


def check_inputs(base, manifest):
    for k, v in manifest.items():
        f = base / k
        must(
            f.is_file() and f.resolve().is_relative_to(base) and sha(f) == v,
            "file integrity: " + k,
        )


def records(arr):
    fields = {"key", "view", "sha_rgb", "peak", "notch", "patch", "welt"}
    db = {}
    for r in arr:
        must(
            set(r) == fields
            and all(math.isfinite(r[z]) for z in ["peak", "notch", "patch", "welt"]),
            "score columns",
        )
        ix = (r["key"], r["view"])
        must(ix not in db, "duplicate image-view")
        db[ix] = r
    ids = sorted(set(k for k, v in db))
    must(
        len(ids) == 96 and set(db) == {(k, v) for k in ids for v in "FLP"}, "incomplete inputs"
    )
    return db, ids


def labels(x, n):
    must(
        len(x) == n and set(Counter(r["family"] for r in x.values()).values()) == {8},
        "family counts",
    )
    must(
        all(
            set(r) == {"family", "lapel", "pocket", "pattern"}
            and all(r[a] in [0, 1] for a in ("lapel", "pocket", "pattern"))
            for r in x.values()
        ),
        "bad label",
    )
    combos = {(r["family"], r["lapel"], r["pocket"], r["pattern"]) for r in x.values()}
    must(len(combos) == n, "factorial grid")


def predict(rows, dev):
    db, ids = records(rows)
    labels(dev, 32)
    must(set(dev) <= set(ids), "development set")
    targets = [k for k in ids if k not in dev]
    cuts = {}
    decisions = []
    min_distance = math.inf
    for attr, v, p, n in [("lapel", "L", "peak", "notch"), ("pocket", "P", "patch", "welt")]:
        votes = {}
        for s, name in [("F", "full"), (v, "local")]:
            gap = {i: db[i, s][p] - db[i, s][n] for i in ids}
            mu = [mean(gap[i] for i, t in dev.items() if t[attr] == b) for b in (0, 1)]
            cut = mean(mu)
            margin = min(abs(gap[k] - cut) for k in targets)
            must(margin > 0, "test tie requires review")
            min_distance = min(margin, min_distance)
            cuts[attr + "_" + name] = dict(means=mu, threshold=cut, nearest=margin)
            votes[name] = {k: int(gap[k] > cut) for k in targets}
        for i in targets:
            decisions.append(
                dict(key=i, attr=attr, full=votes["full"][i], local=votes["local"][i])
            )
    return decisions, dict(cuts=cuts, min_abs_margin=min_distance)


def tab(rows):
    t = {}
    for attr in ("lapel", "pocket", "total"):
        both = Counter(
            (r["full"] == r["truth"], r["local"] == r["truth"])
            for r in rows
            if attr == "total" or r["attr"] == attr
        )
        a, b, c, d = [
            both[k] for k in [(True, True), (True, False), (False, True), (False, False)]
        ]
        t[attr] = dict(
            full=a + b,
            local=a + c,
            fixed=c,
            broken=b,
            net=c - b,
            both_correct=a,
            both_wrong=d,
            n=a + b + c + d,
        )
    return t


def grade(dev, test, pred):
    labels(dev, 32)
    labels(test, 64)
    must(
        not (set(dev) & set(test))
        and not ({v["family"] for v in dev.values()} & {v["family"] for v in test.values()}),
        "overlap",
    )
    must(
        len(pred) == 128
        and {(r["key"], r["attr"]) for r in pred}
        == {(k, a) for k in test for a in ["lapel", "pocket"]},
        "predictions",
    )
    results = [dict(r, truth=test[r["key"]][r["attr"]]) for r in pred]
    per = {
        f: tab([r for r in results if test[r["key"]]["family"] == f])
        for f in sorted({t["family"] for t in test.values()})
    }
    return results, dict(table=tab(results), per_family=per)


def run(case, mode):
    must(sys.flags.isolated and sys.prefix != sys.base_prefix, "use venv and -I")
    must(re.fullmatch("[a-zA-Z0-9_-]+", case), "bad case")
    folder = HERE / case
    must(folder.resolve() == folder and not (folder / "labels").exists(), "invalid case")
    out = folder / "out"
    manifest = read(HERE / "inputs.json")
    check_inputs(HERE, manifest["common"])
    check_inputs(folder, manifest[case]["images"])
    if mode == "infer":
        out.mkdir(exist_ok=False)
        epoch = now()
        start = time.monotonic()
        subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(HERE / "infer.py")],
            cwd=folder,
            timeout=900,
            check=True,
        )
        data = read(out / "worker.json")
        records(lines(out / "raw.jsonl"))
        must(data["raw_sha256"] == sha(out / "raw.jsonl"), "model output")
        write(
            out / "inference.lock.json",
            dict(
                start=epoch,
                end=now(),
                elapsed_s=time.monotonic() - start,
                manifest=sha(HERE / "inputs.json"),
                sha256={f: sha(out / f) for f in ("raw.jsonl", "worker.json")},
            ),
        )
    elif mode == "score":
        lock = read(out / "inference.lock.json")
        must(lock["manifest"] == sha(HERE / "inputs.json"), "changed inputs")
        check_inputs(out, lock["sha256"])
        check_inputs(folder, {"dev.json": manifest[case]["dev"]})
        dev = read(folder / "dev.json")
        votes, cal = predict(lines(out / "raw.jsonl"), dev)
        write(out / "calibration.json", cal)
        write(out / "predictions.jsonl", votes)
        write(
            out / "prediction.lock.json",
            dict(
                end=now(),
                sha256={
                    f: sha(out / f)
                    for f in ("predictions.jsonl", "calibration.json", "inference.lock.json")
                },
            ),
        )
        check_inputs(out, read(out / "prediction.lock.json")["sha256"])
        check_inputs(folder, {"test.json": manifest[case]["test"]})
        results, report = grade(
            dev, read(folder / "test.json"), lines(out / "predictions.jsonl")
        )
        write(out / "items.jsonl", results)
        write(out / "result.json", report)
        write(
            out / "final.lock.json",
            dict(
                end=now(),
                sha256={
                    f: sha(out / f)
                    for f in ("result.json", "items.jsonl", "prediction.lock.json")
                },
            ),
        )
        print(json.dumps(report["table"], indent=2))
    else:
        raise ValueError("infer or score")


if __name__ == "__main__":
    case, mode = sys.argv[1:]
    if mode == "all":
        for m in ("infer", "score"):
            run(case, m)
    else:
        run(case, mode)
