"""Reader-side check of new decisions and Table 1. No access to historical per-item answers."""

import hashlib
import json
from collections import Counter
from pathlib import Path


def check(ok):
    if not ok:
        raise ValueError("L3 verification failed")


root = Path(__file__).resolve().parent
out = root / "clean/B/out"


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


for stage in ["final", "prediction", "inference"]:
    for f, h in read(out / (stage + ".lock.json"))["sha256"].items():
        check(sha(out / f) == h)
check(sha(root / "clean/inputs.json") == read(out / "inference.lock.json")["manifest"])
check(read(out / "worker.json")["calls"] == 288)
rr = [json.loads(s) for s in (out / "items.jsonl").read_bytes().splitlines()]
d = read(root / "clean/B/test.json")
check(
    len(rr) == 128
    and {(r["key"], r["attr"]) for r in rr} == {(k, x) for k in d for x in ("lapel", "pocket")}
)
check(all(r["truth"] == d[r["key"]][r["attr"]] for r in rr))
for attr, want in [
    ("lapel", [33, 50, 24, 7, 17]),
    ("pocket", [43, 26, 6, 23, -17]),
    ("total", [76, 76, 30, 30, 0]),
]:
    c = Counter(
        (r["truth"] == r["full"], r["truth"] == r["local"])
        for r in rr
        if attr == "total" or r["attr"] == attr
    )
    b = c[True, True]
    x = c[True, False]
    y = c[False, True]
    check([b + x, b + y, y, x, y - x] == want)
    got = read(out / "result.json")["table"][attr]
    check([got[k] for k in ("full", "local", "fixed", "broken", "net")] == want)
    print(attr, *want)
print("Table 1: 15/15 cells matched. 128 paired items and 288 model calls.")
