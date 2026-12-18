"""Fixed L4 settings. No feature selection, global centring or tuning."""

import os

# Set limits before importing BLAS-backed libraries.
os.environ.update(
    OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1"
)
import hashlib
import json
import math
import time
import warnings
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

warnings.simplefilter("error", ConvergenceWarning)
tick = time.perf_counter
R = Path.cwd()
OUT = R / "out"
start = tick()


def must(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj, lines=False):
    with p.open("x", encoding="utf8", newline="\n") as f:
        if lines:
            for x in obj:
                f.write(json.dumps(x, allow_nan=False, sort_keys=True) + "\n")
        else:
            json.dump(obj, f, sort_keys=True, allow_nan=False)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def seal(name, *files):
    save(OUT / (name + ".lock.json"), {p.name: sha(p) for p in files})


def unit(x):
    x = x.astype(np.float64)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    must(np.isfinite(n).all() and n.min() > 0, "vector norm")
    return x / n


raw = read(OUT / "raw.json")
index = {(r["key"], r["v"], r["mask"]): i for i, r in enumerate(raw)}
must(len(index) == len(raw) == 672, "image index")
with np.load(OUT / "features.npz", allow_pickle=False) as z:
    X = unit(z["x"])
    G = unit(z["edges"])
must(
    X.shape == (672, 768) and G.shape == (288, 32) and all(not r["mask"] for r in raw[:288]),
    "bad shape",
)


def rgb(k):
    return raw[index[k, "F", ""]]["rgb"]


keys = sorted({r["key"] for r in raw}, key=rgb)
must(len(keys) == len(set(map(rgb, keys))) == 96, "duplicates")
seal("features", OUT / "raw.json", OUT / "features.npz")
dev = read(R / "dev.json")


def mid(t, y):
    mu = [mean(float(v) for v, label in zip(t, y) if label == i) for i in (0, 1)]
    return mean(mu)


def best(t, y, cut):
    u = sorted(set(map(float, t)))
    grid = (
        [math.nextafter(u[0], -math.inf)]
        + [(v + w) * 0.5 for v, w in zip(u, u[1:])]
        + [math.nextafter(u[-1], math.inf)]
    )

    def grade(it):
        d, c = it
        return (int(np.count_nonzero(((t - c) * d > 0) == y)), d, -abs(c - cut), -c)

    return max(product([1, -1], grid), key=grade)


def diff(row, a):
    return row["peak"] - row["notch"] if a == "lapel" else row["patch"] - row["welt"]


def ix(keys, v, m=""):
    return [index[k, v, m] for k in keys]


def fit(x, y):
    m = LogisticRegression(
        C=1.0,
        l1_ratio=0.0,
        fit_intercept=True,
        solver="lbfgs",
        max_iter=2000,
        tol=1e-8,
        random_state=1216,
    )
    m.fit(x, y)
    must(m.classes_.tolist() == [0, 1] and np.isfinite(m.coef_).all(), "bad fit")
    return dict(w=m.coef_[0].tolist(), b=float(m.intercept_[0]), iterations=int(m.n_iter_[0]))


def score(model, z):
    return z @ np.asarray(model["w"]) + model["b"]


def train(label, trainkeys, fold):
    tr = [k for k in keys if k in trainkeys]
    must(set(tr) == set(label), "only training rows allowed")
    f = list(dict.fromkeys(label[k]["family"] for k in tr))
    must(len(tr) == len(f) * 8 and fold not in f, "group leakage")
    models = {}
    for a, v in [("lapel", "L"), ("pocket", "P")]:
        y = np.array([label[k][a] for k in tr], dtype=np.int64)
        must(y.sum() * 2 == len(y), "balance")
        h = models[a] = {}
        for j, view in enumerate(("F", v)):
            ind = ix(tr, view)
            d = np.array([diff(raw[i], a) for i in ind])
            c = mid(d, y)
            sign, s = best(d, y, c)
            h["E" + str(j + 1)] = dict(c=c, sign=1)
            h["S" + str(j + 1)] = dict(c=s, sign=sign)
            h["G" + str(j + 1)] = fit(G[ind], y)
            h["E" + str(j + 3)] = fit(X[ind], y)
    return dict(families=f, train=tr, models=models)


def run(label, fold):
    ismain = fold == "main"
    te = [k for k in keys if k not in label]
    must(len(te) == (64 if ismain else 8), "split")
    t = tick()
    ckpt = OUT / (fold + ".weights.json")
    m = train(label, label.keys(), fold)
    save(ckpt, m)
    reload = read(ckpt)
    must(m == reload, "model mismatch on reload")
    ft = tick() - t
    t = tick()
    records = []
    masked = []
    for a, v in [("lapel", "L"), ("pocket", "P")]:
        for name, h in reload["models"][a].items():
            view = "F" if name[-1] in "13" else v
            ii = ix(te, view)
            if "c" in h:
                s = np.array([h["sign"] * (diff(raw[i], a) - h["c"]) for i in ii])
            else:
                s = score(h, (G if name[0] == "G" else X)[ii])
            for k, w in zip(te, s):
                records.append(
                    dict(
                        scope="main" if ismain else "logo",
                        fold=fold,
                        key=k,
                        attr=a,
                        method=name,
                        score=float(w),
                        pred=int(w > 0),
                    )
                )
            if ismain and name in ("E3", "E4"):
                jj = ix(te, view, v)
                for k, i, w in zip(te, jj, score(h, X[jj])):
                    masked.append(
                        dict(
                            key=k,
                            method=name,
                            attr=a,
                            rgb=raw[i]["rgb"],
                            score=float(w),
                            pred=int(w > 0),
                        )
                    )
    file = OUT / (fold + ".jsonl")
    save(file, records, True)
    seal(fold, ckpt, file)
    return records, masked, dict(fit_and_reload_s=ft, predict_and_seal_s=tick() - t)


def swaps():
    order = list(dict.fromkeys(dev[k]["family"] for k in keys if k in dev))
    tr = [k for k in keys if k in dev]
    te = [k for k in keys if k not in dev]
    rows = []
    models = {}
    for a, v in [("lapel", "L"), ("pocket", "P")]:
        for bits in product([0, 1], repeat=4):
            mask = "".join(map(str, bits))
            inv = dict(zip(order, bits))
            y = np.array([dev[k][a] ^ inv[dev[k]["family"]] for k in tr])
            models[a + mask] = fit(X[ix(tr, v)], y)
    save(OUT / "exchange.weights.json", dict(families=order, models=models))
    reload = read(OUT / "exchange.weights.json")["models"]
    for a, v in [("lapel", "L"), ("pocket", "P")]:
        for name, h in reload.items():
            if not name.startswith(a):
                continue
            for k, s in zip(te, score(h, X[ix(te, v)])):
                rows.append(
                    dict(key=k, attr=a, mask=name[len(a) :], score=float(s), pred=int(s > 0))
                )
    save(OUT / "exchange.jsonl", rows, True)
    seal(
        "diagnostics",
        OUT / "exchange.jsonl",
        OUT / "exchange.weights.json",
        OUT / "masked.jsonl",
    )
    return rows


must(len(dev) == 32 and len({r["family"] for r in dev.values()}) == 4, "development roster")
pred, masked, mt = run(dev, "main")
save(OUT / "masked.jsonl", masked, True)
t = tick()
ex = swaps()
et = tick() - t
print("Main and diagnostic predictions sealed. Opening evaluation labels.", flush=True)
test = read(R / "test.json")
allrows = {**dev, **test}
must(
    set(allrows) == set(keys)
    and len(test) == 64
    and not ({v["family"] for v in test.values()} & {v["family"] for v in dev.values()}),
    "crossing",
)
unique = {}
for v in "FLP":
    groups = {}
    for k, r in allrows.items():
        h = raw[index[k, v, ""]]["rgb"]
        must(
            groups.setdefault(h, r["family"]) == r["family"], "identical pixels cross families"
        )
    unique[v] = len(groups)


def diagnostic():
    d = {}
    for a in ("lapel", "pocket"):
        e = {r["key"]: r for r in pred if r["attr"] == a and r["method"] == "E4"}
        y = {k: r[a] for k, r in test.items()}
        perm = {}
        for r in ex:
            if r["attr"] != a:
                continue
            m = r["mask"]
            k = r["key"]
            perm[m] = perm.get(m, 0) + int(r["pred"] == y[k])
            if m == "0000":
                must(e[k]["score"] == r["score"], "no-op exchange")
        other = "lapel" if a == "pocket" else "pocket"
        z = {}
        for n in ["E3", "E4"]:
            p = {r["key"]: r for r in masked if r["attr"] == a and r["method"] == n}
            pairs = {}
            for k, r in test.items():
                pairs.setdefault((r["family"], r[other], r["pattern"]), []).append(p[k])
            must(
                len(pairs) == 32
                and all(
                    len(pair) == 2
                    and pair[0]["rgb"] == pair[1]["rgb"]
                    and pair[0]["pred"] == pair[1]["pred"]
                    and abs(pair[0]["score"] - pair[1]["score"]) <= 1e-10
                    for pair in pairs.values()
                ),
                "masked pair disagrees",
            )
            z[n] = dict(same=len(pairs), correct=sum(p[k]["pred"] == y[k] for k in p))
            must(z[n]["correct"] == 32, "masked accuracy")
        d[a] = dict(exchange=perm, masked=z)
    return d


diag = diagnostic()
save(OUT / "diagnostic.json", diag)
times = {"main": mt}
for fold in sorted({r["family"] for r in allrows.values()}):
    held = {k: v for k, v in allrows.items() if v["family"] == fold}
    learn = {k: v for k, v in allrows.items() if k not in held}
    must(len(learn) == 88 and len(held) == 8, "family size")
    pp, _, times[fold] = run(learn, fold)
    pred.extend(pp)
must(len(times) == 13 and len(pred) == 2560, "missing folds")
save(OUT / "pred.jsonl", pred, True)
save(
    OUT / "training.json",
    dict(
        versions=[sklearn.__version__, scipy.__version__],
        seconds=tick() - start,
        exchange_s=et,
        seconds_by_fold=times,
        distinct_views=unique,
    ),
)
seal("training", OUT / "pred.jsonl", OUT / "diagnostic.json", OUT / "training.json")
print("12 group folds and controls sealed.", flush=True)
