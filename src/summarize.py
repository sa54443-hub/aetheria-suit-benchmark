"""Recount the two L4 splits from completed predictions. Standard library only.

Usage: python -B -X utf8 summarize.py PATH_TO_RUN
All counts refer to one attribute at a time. No fit or threshold adjustment.
"""

import json
import math
import re
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

BASELINE = {"lapel": "E2", "pocket": "E1"}
METHODS = ("E1", "E2", "E3", "E4", "S1", "S2", "G1", "G2")
BITS = (0, 1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON member")
    return obj


def binary(x):
    return type(x) is int and x in BITS


def read_design(path, n_families):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    require(isinstance(data, dict) and len(data) == n_families * 8, "design size")
    cells = set()
    flap = {}
    for key, row in data.items():
        require(re.fullmatch(r"[0-9a-fA-F]{32}", key), "image key")
        f = row["family"]
        require(isinstance(f, str) and f and f != "main", "family key")
        require(all(binary(row[a]) for a in (*BASELINE, "pattern", "flap")), "design label")
        require(flap.setdefault(f, row["flap"]) == row["flap"], "flap varies within family")
        cells.add((f, row["lapel"], row["pocket"], row["pattern"]))
    require(len(flap) == n_families and 2 * sum(flap.values()) == n_families, "family balance")
    require(cells == set(product(flap, BITS, BITS, BITS)), "factor grid")
    return data


def read_predictions(path, designs):
    # Each (scope, attribute, method) must cover the entire split exactly once.
    groups = {(s, a, m): {} for s, a, m in product(designs, BASELINE, METHODS)}
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=unique_object)
            s, a, m, key = (row[k] for k in ("scope", "attr", "method", "key"))
            msg = f"pred.jsonl line {line_no}"
            require((s, a, m) in groups and key in designs[s], "unexpected prediction " + msg)
            expected = "main" if s == "main" else designs[s][key]["family"]
            require(row["fold"] == expected, "wrong fold " + msg)
            score, pred = row["score"], row["pred"]
            require(
                type(score) in (int, float) and math.isfinite(score), "invalid score " + msg
            )
            require(binary(pred) and pred == int(score > 0), "decision rule " + msg)
            group = groups[s, a, m]
            require(key not in group, "duplicate prediction " + msg)
            group[key] = (score, pred)
    for (s, a, m), group in groups.items():
        require(group.keys() == designs[s].keys(), f"incomplete predictions {s} {a} {m}")
    return groups


def summarize(data, attr, methods, method):
    other = "lapel" if attr == "pocket" else "pocket"
    ref = BASELINE[attr]
    current = methods[method]
    correct = {
        m: {k for k, (_, p) in preds.items() if p == data[k][attr]}
        for m, preds in methods.items()
    }
    good = correct[method]

    def changes(keys, versus):
        before = correct[versus]
        fixed = len(keys & (good - before))
        broken = len(keys & (before - good))
        return dict(fixed=fixed, broken=broken, net=fixed - broken)

    def counts(keys, single_pattern=False):
        # At fixed family and other structure, the four cells are indexed by
        # (target structure, pattern). No comparison ever crosses a fold.
        blocks = defaultdict(dict)
        for k in keys:
            row = data[k]
            blocks[row["family"], row[other]][row[attr], row["pattern"]] = k
        structure = [
            (block[0, p], block[1, p])
            for block in blocks.values()
            for p in BITS
            if (0, p) in block
        ]
        ordered = sum(current[a][0] < current[b][0] for a, b in structure)
        ties = sum(current[a][0] == current[b][0] for a, b in structure)
        both = sum(a in good and b in good for a, b in structure)
        n = len(keys)
        require(2 * len(structure) == n and both <= ordered, "structure pair accounting")
        result = dict(
            n=n,
            correct=len(keys & good),
            class0=sum(data[k][attr] == 0 for k in keys & good),
            class1=sum(data[k][attr] == 1 for k in keys & good),
            zero_scores=sum(current[k][0] == 0 for k in keys),
            structure_pairs=len(structure),
            ordered=ordered,
            ties=ties,
            reversed=len(structure) - ordered - ties,
            structure_both=both,
            **changes(keys, ref),
        )
        require(result["correct"] == len(keys & correct[ref]) + result["net"], "net accounting")
        if single_pattern:
            # A single-pattern slice has no pattern pairs or complete quartets.
            return result
        fabric = [(b[t, 0], b[t, 1]) for b in blocks.values() for t in BITS]
        flip = sum(current[a][1] != current[b][1] for a, b in fabric)
        pattern_both = sum(a in good and b in good for a, b in fabric)
        require(n == 2 * len(fabric) == 4 * len(blocks), "pattern pair accounting")
        require(result["correct"] == 2 * pattern_both + flip, "pattern accounting")
        result.update(
            pattern_pairs=len(fabric),
            flip=flip,
            pattern_both=pattern_both,
            quartets=len(blocks),
            quartet=sum(set(b.values()) <= good for b in blocks.values()),
        )
        return result

    def split(field):
        parts = defaultdict(set)
        for k, row in data.items():
            parts[row[field]].add(k)
        return {str(v): counts(keys, field == "pattern") for v, keys in parts.items()}

    keys = set(data)
    result = counts(keys)
    families = split("family")
    nets = [r["net"] for r in families.values()]
    require(sum(nets) == result["net"], "family net accounting")
    # Sensitivity only: omit one evaluated family, without refitting.
    result.update(
        baseline=ref,
        by_family=families,
        by_pattern=split("pattern"),
        by_flap=split("flap"),
        families_improved=sum(x > 0 for x in nets),
        families_declined=sum(x < 0 for x in nets),
        omit_one_net_min=result["net"] - max(nets),
        omit_one_net_max=result["net"] - min(nets),
        versus={m: changes(keys, m) for m in METHODS},
    )
    rescued = correct[ref] - correct["E1" if ref == "E2" else "E2"]
    result.update(baseline_rescued=len(rescued), rescued_retained=len(rescued & good))
    # Index rows are target=0,1. Columns are pattern=0,1. Every value is a
    # prediction (not a label or a correctness flag). The same images recur.
    lookup = {(r["family"], r[other], r[attr], r["pattern"]): k for k, r in data.items()}
    index = {}
    for family, o in product(sorted(families), BITS):
        matrix = [[current[lookup[family, o, t, p]][1] for p in BITS] for t in BITS]
        index.setdefault(family, {})[str(o)] = matrix
    require(
        sum(matrix == [[0, 0], [1, 1]] for part in index.values() for matrix in part.values())
        == result["quartet"],
        "quartet accounting",
    )
    result.update(quartet_fixed_attr=other, quartet_predictions=index)
    return result


def main(root):
    dev = read_design(root / "dev.json", 4)
    test = read_design(root / "test.json", 8)
    require(dev.keys().isdisjoint(test), "split image overlap")
    require(
        {r["family"] for r in dev.values()}.isdisjoint(r["family"] for r in test.values()),
        "split family overlap",
    )
    designs = {"main": test, "logo": dev | test}
    out = root / "out"
    groups = read_predictions(out / "pred.jsonl", designs)
    report = {}
    for scope, data in designs.items():
        report[scope] = {}
        for attr in BASELINE:
            methods = {m: groups[scope, attr, m] for m in METHODS}
            report[scope][attr] = {m: summarize(data, attr, methods, m) for m in METHODS}
    payload = json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with (out / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -B -X utf8 summarize.py PATH_TO_RUN")
    main(Path(sys.argv[1]))
