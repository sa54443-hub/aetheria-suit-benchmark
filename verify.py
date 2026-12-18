"""Offline verification of the published prediction tables. Python 3.12, standard library only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

ROOT = Path(__file__).resolve().parent
MANIFEST = "CHECKSUMS.sha256"
MUST_HAVE = {
    "verify.py",
    "test_verify.py",
    "src/independent.py",
    "reference/pred.jsonl",
    "data/dev.json",
    "data/test.json",
    "data/masks.json",
}
ATTRS = ("lapel", "pocket")
METHODS = ("E1", "E2", "E3", "E4", "S1", "S2", "G1", "G2")
SCORE_TOLERANCE = 1e-4
EXPECTED = {
    ("main", "lapel"): (33, 50, 46, 52, 32, 48, 34, 46),
    ("main", "pocket"): (43, 26, 43, 60, 44, 32, 38, 60),
    ("logo", "lapel"): (50, 78, 76, 84, 46, 78, 52, 72),
    ("logo", "pocket"): (62, 38, 72, 88, 61, 38, 65, 92),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_path(root, name):
    """Use canonical relative names. Reject traversal, device paths and reparse links."""
    name = name.removeprefix("./")
    parts = name.split("/")
    require(
        not any(c in name for c in "\\:\0\r\n")
        and all(
            x
            and x not in (".", "..")
            and not x.endswith((" ", "."))
            and not PureWindowsPath(x).is_reserved()
            for x in parts
        ),
        "Unsafe checksum path",
    )
    path = root
    for part in parts:
        path = path / part
        require(
            not path.is_symlink() and not path.is_junction(),
            "Links are not allowed in checksum paths",
        )
    require(
        path.resolve(strict=True).is_relative_to(root) and path.is_file(),
        "Invalid checksum target",
    )
    return path


def verify_files(root):
    root = root.resolve(strict=True)
    listing = checked_path(root, MANIFEST).read_text(encoding="utf-8-sig")
    files, seen = set(), set()
    for n, line in enumerate(listing.splitlines(), 1):
        match = re.fullmatch(r"([0-9A-Fa-f]{64})  (.+)", line)
        require(match, f"Malformed checksum line {n}")
        expected, name = match.groups()
        path = checked_path(root, name)
        name = path.relative_to(root).as_posix()
        require(
            name.casefold() not in seen and name.casefold() != MANIFEST.casefold(),
            f"Duplicate or self-referential checksum on line {n}",
        )
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        require(digest == expected.lower(), f"Checksum mismatch: {name}")
        files.add(name)
        seen.add(name.casefold())
    require(MUST_HAVE <= files, "Checksum manifest omits a required file")
    return files


def unique_object(pairs):
    result = dict(pairs)
    require(len(result) == len(pairs), "Duplicate JSON field")
    return result


def parse(text):
    return json.loads(text, object_pairs_hook=unique_object)


def bit(x):
    return type(x) is int and x in (0, 1)


def roster(root, files):
    data = root / "data"

    def load(name):
        return parse((data / (name + ".json")).read_text(encoding="utf-8-sig"))

    dev, test, masks = load("dev"), load("test"), load("masks")
    families = set()
    for rows, n in ((dev, 4), (test, 8)):
        require(isinstance(rows, dict) and len(rows) == n * 8, "Wrong split size")
        for key, row in rows.items():
            require(re.fullmatch("[a-f0-9]{32}", key), "Invalid image key")
            require(f"data/images/{key}.png" in files, "Missing image checksum")
            require(all(bit(row[k]) for k in (*ATTRS, "pattern", "flap")), "Non-binary label")
            require(type(row["family"]) is str and row["family"], "Invalid family")
        group = {r["family"] for r in rows.values()}
        require(
            len(group) == n and families.isdisjoint(group), "Invalid or overlapping families"
        )
        families.update(group)
        for family in group:
            members = [r for r in rows.values() if r["family"] == family]
            grid = sorted((r["lapel"], r["pocket"], r["pattern"]) for r in members)
            require(
                grid == list(itertools.product((0, 1), repeat=3)), "Incomplete family design"
            )
            require(len({r["flap"] for r in members}) == 1, "Flap varies within a family")
        require(sum(r["flap"] for r in rows.values()) == n * 4, "Flap groups are unbalanced")
    require(
        dev.keys().isdisjoint(test) and set(masks) == dev.keys() | test.keys(),
        "Image key overlap or incomplete masks",
    )
    return {"main": test, "logo": {**dev, **test}}


def load_predictions(path, sets):
    result = {}
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            row = parse(line)
            scope, key, attr, method = (row[f] for f in ("scope", "key", "attr", "method"))
            require(
                scope in sets and key in sets[scope] and attr in ATTRS and method in METHODS,
                f"Invalid prediction identity on line {line_number}",
            )
            expected_fold = "main" if scope == "main" else sets[scope][key]["family"]
            require(row["fold"] == expected_fold, f"Wrong fold on line {line_number}")
            score, pred = row["score"], row["pred"]
            require(
                type(score) in (int, float) and math.isfinite(score), "Invalid decision score"
            )
            require(
                bit(pred) and pred == int(score > 0), "Prediction disagrees with score sign"
            )
            index = (scope, key, attr, method)
            require(index not in result, "Duplicate prediction")
            result[index] = (pred, score)
    require(
        len(result) == sum(map(len, sets.values())) * len(ATTRS) * len(METHODS),
        "Incomplete prediction grid",
    )
    return result


def tally(sets, predictions):
    # A truth match is computed per image. Net gains cannot hide opposing flips.
    correct = {
        (s, a, m): {k for k, r in rows.items() if predictions[s, k, a, m][0] == r[a]}
        for s, rows in sets.items()
        for a in ATTRS
        for m in METHODS
    }
    counts = {pair: tuple(len(correct[*pair, m]) for m in METHODS) for pair in EXPECTED}
    require(counts == EXPECTED, "Method totals disagree with the published tables")
    transitions = {}
    for a, expected in (("lapel", (33, 50, 24, 7, 17)), ("pocket", (43, 26, 6, 23, -17))):
        old, new = (correct["main", a, m] for m in ("E1", "E2"))
        t = (len(old), len(new), len(new - old), len(old - new), len(new) - len(old))
        require(t == expected, f"Table 1 transitions disagree for {a}")
        transitions[a] = t
    transitions["total"] = tuple(map(sum, zip(*transitions.values())))
    require(transitions["total"] == (76, 76, 30, 30, 0), "Table 1 totals disagree")
    gaps = {}
    for s, expected in (("main", (60, 0, 0, 4)), ("logo", (88, 0, 4, 4))):
        e, g = (correct[s, "pocket", m] for m in ("E4", "G2"))
        gaps[s] = (len(e & g), len(e - g), len(g - e), len(sets[s]) - len(e | g))
        require(gaps[s] == expected, f"E4/G2 paired comparison failed for {s}")
    test = sets["main"]
    old, new = (correct["main", "pocket", m] for m in ("E1", "E4"))

    def families(keys):
        return Counter(test[k]["family"] for k in keys)

    winning = len(families(new) - families(old))
    classes = tuple(sum(test[k]["pocket"] == v for k in new) for v in (0, 1))
    lapel = correct["main", "lapel", "E4"]
    require(
        len(new) >= 48
        and len(new) - len(old) >= 5
        and len(lapel) >= 50
        and winning >= 5
        and min(classes) >= 20,
        "Main acceptance criteria failed",
    )
    require(
        len(correct["logo", "pocket", "E4"]) > len(correct["logo", "pocket", "E1"])
        and len(correct["logo", "lapel", "E4"]) >= len(correct["logo", "lapel", "E2"]),
        "Leave-one-family-out criteria failed",
    )
    require(
        (winning, classes, len(lapel & new), len(new - old), len(old - new))
        == (7, (28, 32), 48, 20, 3),
        "Per-family, class or paired outcomes disagree",
    )
    return transitions, counts, gaps, winning, classes


def compare(reference, candidate):
    require(reference.keys() == candidate.keys(), "Prediction identities differ")
    require(
        all(v[0] == candidate[k][0] for k, v in reference.items()),
        "A prediction changed relative to the reference",
    )
    worst = max(abs(v[1] - candidate[k][1]) for k, v in reference.items())
    require(worst <= SCORE_TOLERANCE, f"Score drift {worst:.8g} exceeds {SCORE_TOLERANCE:g}")
    return worst


def report(result):
    transitions, counts, gaps, winning, classes = result
    print("\nTable 1       Full  Local  Fixed  Lost   Net")
    for label, (full, local, fixed, lost, net) in transitions.items():
        print(f"{label:<12}{full:6}{local:7}{fixed:7}{lost:6}{net:+6}")
    print("Fixed = wrong to right. Lost = right to wrong.")
    print("\nCorrect predictions        " + "".join(f"{m:>5}" for m in METHODS))
    for (scope, attr), values in counts.items():
        group = "Main / 64" if scope == "main" else "Held family / 96"
        print(f"{group:<18}{attr:<9}" + "".join(f"{v:5}" for v in values))
    print("\nPocket comparison       Both right   E4 only   G2 only  Both wrong")
    for scope, (both, e, g, neither) in gaps.items():
        name = "Main" if scope == "main" else "Held family"
        print(f"{name:<24}{both:10}{e:10}{g:10}{neither:12}")
    print(
        f"Pocket gain in {winning}/8 families. E4 by class: {classes[0]}/32 and {classes[1]}/32."
    )
    print("PASS: main and leave-one-family-out criteria for the supplied prediction rows.")
    print(
        "Both splits reuse the same synthetic collection. This check does not run training or inference."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pred", type=Path, help="Also check a new prediction JSONL against the reference."
    )
    args = parser.parse_args()
    files = verify_files(ROOT)
    sets = roster(ROOT, files)
    reference = load_predictions(ROOT / "reference" / "pred.jsonl", sets)
    result = tally(sets, reference)
    if args.pred is not None:
        candidate = load_predictions(args.pred, sets)
        worst = compare(reference, candidate)
        require(tally(sets, candidate) == result, "Candidate tables differ")
        print(
            f"Candidate matched all {len(reference):,} decisions. Maximum score drift: {worst:.8g}."
        )
    print(f"Verified {len(files):,} checksums and {len(reference):,} reference rows.")
    report(result)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, OverflowError, RecursionError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        sys.exit(1)
