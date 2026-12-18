"""Independent L4 row audit. Usage: python -B independent.py PATH_TO_RUN

Reads dev.json, test.json and out/pred.jsonl only. No fitting, image access,
production imports or file writes. Exit 0 means the rows were audited, even if
the research hypothesis failed. Exit 2 means invalid or incomplete evidence.
"""

import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

ATTRS = ("lapel", "pocket")
STRUCTURE = ("E1", "E2", "E3", "E4")
METHODS = STRUCTURE + ("S1", "S2", "G1", "G2")
SCOPES = ("main", "logo")
FIXED = {"lapel": "E2", "pocket": "E1"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def no_duplicates(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def parse(text):
    return json.loads(text, object_pairs_hook=no_duplicates)


def bit(x):
    return type(x) is int and x in (0, 1)


def load_group(path, families_expected):
    labels = parse(path.read_text(encoding="utf-8-sig"))
    require(type(labels) is dict and len(labels) == 8 * families_expected, "split size")
    families = defaultdict(list)
    for key, row in labels.items():
        require(re.fullmatch("[a-f0-9A-F]{32}", key), "invalid anonymous key")
        require(all(bit(row[a]) for a in (*ATTRS, "pattern", "flap")), "non-binary label")
        require(isinstance(row["family"], str) and row["family"].strip(), "family")
        families[row["family"]].append(row)
    require(len(families) == families_expected, "family count")
    flags = []
    for rows in families.values():
        levels = [(r["lapel"], r["pocket"], r["pattern"]) for r in rows]
        require(sorted(levels) == list(product((0, 1), repeat=3)), "incomplete 2x2x2 family")
        require(len({r["flap"] for r in rows}) == 1, "flap varies within family")
        flags.append(rows[0]["flap"])
    require(2 * sum(flags) == families_expected, "unbalanced flap")
    return labels


def load_rows(run, rosters):
    out = {scope: {} for scope in SCOPES}
    with (run / "out" / "pred.jsonl").open(encoding="utf-8-sig") as stream:
        for n, line in enumerate(stream, 1):
            p = parse(line)
            s, k, a, m = (p[x] for x in ("scope", "key", "attr", "method"))
            require(
                s in SCOPES and k in rosters[s] and a in ATTRS and m in METHODS,
                f"unexpected identity, scope, method or task in row {n}",
            )
            expected = "main" if s == "main" else rosters[s][k]["family"]
            require(p["fold"] == expected, f"out-of-fold identity mismatch in row {n}")
            score = p["score"]
            require(
                type(score) in (int, float) and math.isfinite(score),
                f"invalid score in row {n}",
            )
            require(
                bit(p["pred"]) and p["pred"] == int(score > 0),
                f"score/pred mismatch in row {n}",
            )
            require((k, a, m) not in out[s], f"duplicate prediction in row {n}")
            out[s][k, a, m] = score
    for s in SCOPES:
        expected = set(product(rosters[s], ATTRS, METHODS))
        require(expected == set(out[s]), f"incomplete prediction grid in {s}")
    return out


def change(old, new, keys):
    matrix = Counter((old[k], new[k]) for k in keys)
    gain, loss = matrix[False, True], matrix[True, False]
    return dict(
        n=len(keys),
        old_correct=matrix[True, True] + loss,
        new_correct=matrix[True, True] + gain,
        wrong_to_right=gain,
        right_to_wrong=loss,
        net=gain - loss,
        both_right=matrix[True, True],
        both_wrong=matrix[False, False],
    )


def pair_stats(rows, scores, a, m):
    other = "lapel" if a == "pocket" else "pocket"
    target, cloth, quads = defaultdict(dict), defaultdict(dict), defaultdict(list)
    for k, r in rows.items():
        g = r["family"], r[other]
        score = scores[k, a, m]
        ok = (score > 0) == r[a]
        target[g, r["pattern"]][r[a]] = score
        cloth[g, r[a]][r["pattern"]] = ok
        quads[g].append(ok)
    require(
        len(target) == len(cloth) == len(rows) // 2 and len(quads) == len(rows) // 4,
        "pairing cardinality",
    )
    # On a cloth pair the truth is unchanged, so exactly one right implies a flip.
    rank = Counter((v[1] > v[0]) - (v[1] < v[0]) for v in target.values())
    pair = Counter((v[0], v[1]) for v in cloth.values())
    return dict(
        pairs=len(target),
        ordered=rank[1],
        reversed=rank[-1],
        tied=rank[0],
        target_both_right=sum(v[0] <= 0 < v[1] for v in target.values()),
        pattern_flips=pair[False, True] + pair[True, False],
        pattern_right_to_wrong=pair[True, False],
        pattern_wrong_to_right=pair[False, True],
        pattern_both_right=pair[True, True],
        pattern_both_wrong=pair[False, False],
        quartets=len(quads),
        quartets_all_right=sum(all(q) for q in quads.values()),
    )


def summarize(rows, scores):
    families = sorted({r["family"] for r in rows.values()})
    grouped = {f: [k for k, r in rows.items() if r["family"] == f] for f in families}
    counts, audit, correctness = {}, {}, {}
    for a in ATTRS:
        fixed = FIXED[a]
        ok = {m: {k: (scores[k, a, m] > 0) == r[a] for k, r in rows.items()} for m in METHODS}
        correctness[a] = ok
        counts[a] = {m: sum(ok[m].values()) for m in METHODS}
        pairs = {m: pair_stats(rows, scores, a, m) for m in STRUCTURE}

        def compare(ref, candidate, selected):
            return change(ok[ref], ok[candidate], selected)

        family = {}
        for f, keys in grouped.items():
            family[f] = dict(
                correct={m: sum(ok[m][k] for k in keys) for m in METHODS},
                vs_fixed=compare(fixed, "E4", keys),
                without_family_net=compare(fixed, "E4", set(rows) - set(keys))["net"],
            )
        by = {}
        for feature in (a, "flap", "pattern"):
            by[feature] = {}
            for b in (0, 1):
                keys = [k for k in rows if rows[k][feature] == b]
                by[feature][str(b)] = dict(
                    correct={m: sum(ok[m][k] for k in keys) for m in METHODS},
                    vs_fixed=compare(fixed, "E4", keys),
                )
        contrasts = {
            new + "_vs_" + old: compare(old, new, rows)
            for old, new in (
                ("E1", "E2"),
                ("E2", "E4"),
                ("E1", "E3"),
                ("E3", "E4"),
                ("S1", "E3"),
                ("G1", "E3"),
                ("S2", "E4"),
                ("G2", "E4"),
                ("S1", "E4"),
                ("G1", "E4"),
            )
        }
        changed = [k for k in rows if not ok["E1"][k] and ok["E2"][k]]
        base, new = pairs[fixed], pairs["E4"]
        stable = new["pattern_flips"] < base["pattern_flips"] and all(
            new[n] >= base[n] for n in ("pattern_both_right", "ordered", "target_both_right")
        )
        leave = [r["without_family_net"] for r in family.values()]
        audit[a] = dict(
            fixed=fixed,
            vs_fixed=compare(fixed, "E4", rows),
            contrasts=contrasts,
            by_family=family,
            by_level=by,
            leave_one_net_range=[min(leave), max(leave)],
            improved_families=sum(d["vs_fixed"]["net"] > 0 for d in family.values()),
            pairs=pairs,
            stable_preserving_structure=stable,
            E1_to_E2_rescued=len(changed),
            rescued_kept_by_E4=sum(ok["E4"][k] for k in changed),
            score_zero={m: sum(scores[k, a, m] == 0 for k in rows) for m in METHODS},
            S2_at_least_E4=counts[a]["S2"] >= counts[a]["E4"],
            G2_at_least_E4=counts[a]["G2"] >= counts[a]["E4"],
        )
    joint = {}
    for m in (*METHODS, "fixed"):
        method = FIXED if m == "fixed" else {a: m for a in ATTRS}
        matches = [sum(correctness[a][method[a]][k] for a in ATTRS) for k in rows]
        joint[m] = dict(
            attribute_correct=sum(matches),
            both=matches.count(2),
            one=matches.count(1),
            neither=matches.count(0),
        )
    return counts, dict(
        n=len(rows),
        families=len(families),
        predictions=len(scores),
        by_attr=audit,
        joint=joint,
        E3_matches_or_exceeds_E4_both=all(counts[a]["E3"] >= counts[a]["E4"] for a in ATTRS),
    )


def audit(run):
    dev, test = load_group(run / "dev.json", 4), load_group(run / "test.json", 8)
    require(not (dev.keys() & test.keys()), "development and test key collision")
    require(
        {r["family"] for r in dev.values()}.isdisjoint({r["family"] for r in test.values()}),
        "development and test families overlap",
    )
    rosters = {"main": test, "logo": {**dev, **test}}
    scores = load_rows(run, rosters)
    counts, details = {}, {}
    for s in SCOPES:
        counts[s], details[s] = summarize(rosters[s], scores[s])
    main = details["main"]["by_attr"]
    logo = details["logo"]["by_attr"]
    checks = {}
    for a, expected in (
        ("lapel", (33, 50, 24, 7, 20, 30, 21, 10)),
        ("pocket", (43, 26, 6, 23, 30, 12, 7, 18)),
    ):
        change12 = main[a]["contrasts"]["E2_vs_E1"]
        p1, p2 = main[a]["pairs"]["E1"], main[a]["pairs"]["E2"]
        got = (
            change12["old_correct"],
            change12["new_correct"],
            change12["wrong_to_right"],
            change12["right_to_wrong"],
            p1["ordered"],
            p2["ordered"],
            p1["pattern_flips"],
            p2["pattern_flips"],
        )
        checks[a] = got == expected
    pocket = main["pocket"]
    gates = dict(
        pocket_at_least_48=counts["main"]["pocket"]["E4"] >= 48,
        pocket_gain_at_least_5=pocket["vs_fixed"]["net"] >= 5,
        lapel_at_least_50=counts["main"]["lapel"]["E4"] >= 50,
        pocket_improves_5_families=pocket["improved_families"] >= 5,
        pocket_each_class_20=all(
            r["correct"]["E4"] >= 20 for r in pocket["by_level"]["pocket"].values()
        ),
        logo_pocket_gain=logo["pocket"]["vs_fixed"]["net"] > 0,
        logo_lapel_preserved=logo["lapel"]["vs_fixed"]["net"] >= 0,
    )
    status = (
        "insufficient"
        if not all(checks.values())
        else ("pass" if all(gates.values()) else "fail")
    )
    return dict(
        counts=counts,
        acceptance=dict(
            status=status,
            historical_checks=checks,
            gates=gates,
            scope="prediction rows only, conditional on independent pipeline checks",
            excluded=["training inputs", "two-environment replay", "mask and label swaps"],
        ),
        splits=dict(
            dev=32,
            test=64,
            keys_disjoint=True,
            families_disjoint=True,
            balanced_factorial=True,
            logo_fold_matches_family=True,
        ),
        main=details["main"],
        logo=details["logo"],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.run), allow_nan=False, ensure_ascii=True))
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        print(
            json.dumps(
                {"counts": {}, "acceptance": {"status": "insufficient"}, "error": str(exc)}
            )
        )
        sys.exit(2)
