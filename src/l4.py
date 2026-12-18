"""Aetheria L4. Offline once the pinned model and wheels are installed."""

import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def digest(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def check(b, s):
    if not b:
        raise ValueError(s)


def read(f):
    return json.loads(f.read_bytes())


def save(p, d):
    with p.open("x", encoding="utf8") as f:
        json.dump(d, f, indent=2, sort_keys=True)


def run(case):
    check(
        sys.flags.isolated and sys.prefix != sys.base_prefix and case in ["A", "B"],
        "use -I in venv",
    )
    t = time.perf_counter
    start = t()
    stamp = now()
    r = BASE / case
    out = r / "out"
    check(not out.exists(), "use a clean extraction; existing results are read-only")
    lock = read(BASE / (case + ".manifest.json"))
    for path, sha in lock.items():
        f = BASE / path
        check(
            f.resolve().is_relative_to(BASE) and f.is_file() and digest(f) == sha,
            "file differs: " + path,
        )
    check(
        len(list((r / "images").iterdir())) == 96
        and len(list((BASE / "model").iterdir())) == 3,
        "extra inputs",
    )
    out.mkdir()
    save(out / "start.json", dict(hkt=stamp, manifest=digest(BASE / (case + ".manifest.json"))))
    times = {}
    for name, args in [("encode", []), ("train", []), ("summarize", [r])]:
        step = t()
        subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", BASE / (name + ".py"), *args],
            cwd=r,
            check=True,
            timeout=max(0.1, 1800 - (step - start)),
        )
        times[name] = t() - step
    for seal in out.glob("*.lock.json"):
        for f, d in read(seal).items():
            check(digest(out / f) == d, "bad seal " + f)
    results = read(out / "summary.json")
    lapel = results["main"]["lapel"]
    p = results["main"]["pocket"]
    check(
        [
            (
                z["E1"]["correct"],
                z["E2"]["correct"],
                z["E2"]["versus"]["E1"]["fixed"],
                z["E2"]["versus"]["E1"]["broken"],
            )
            for z in (lapel, p)
        ]
        == [(33, 50, 24, 7), (43, 26, 6, 23)],
        "L3 table mismatch",
    )
    controls = read(out / "diagnostic.json")
    for a in ["lapel", "pocket"]:
        check(
            controls[a]["exchange"]["0000"] == results["main"][a]["E4"]["correct"],
            "swap control",
        )
    grouped = results["logo"]
    gates = dict(
        pocket=p["E4"]["correct"] >= 48 and p["E4"]["net"] >= 5,
        lapel=lapel["E4"]["correct"] >= 50,
        family=p["E4"]["families_improved"] >= 5,
        classes=min(p["E4"]["class0"], p["E4"]["class1"]) >= 20,
        logo_lapel=grouped["lapel"]["E4"]["net"] >= 0,
        logo_pocket=grouped["pocket"]["E4"]["net"] > 0,
    )
    totals = {
        s: {a: {n: v["correct"] for n, v in rr.items()} for a, rr in scope.items()}
        for s, scope in results.items()
    }
    dt = t() - start
    check(dt <= 1800, "budget")
    save(
        out / "complete.json",
        dict(
            hkt=now(),
            duration=dt,
            stages=times,
            gates=gates,
            counts=totals,
            files={p.name: digest(p) for p in out.iterdir() if p.is_file()},
        ),
    )
    print("completed", case, round(dt, 2), "s", gates, totals, flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "B")
