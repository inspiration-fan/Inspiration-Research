"""Recompute the paper from complete CUDA event logs. Python >=3.10, NumPy."""

import csv, hashlib, math, sys
from pathlib import Path
from itertools import combinations
from collections import defaultdict, Counter
from statistics import geometric_mean as gm
import numpy as np
import support

ROOT = Path(__file__).resolve().parent
R = ROOT / "records"


def read(name):
    with (R / (name + ".csv")).open() as f:
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("pass", "m", "k", "h", "p", "fork", "gate"))
            t = np.fromstring(r["samples_ns"], dtype=float, sep=" ") / 8000
            assert (
                np.isfinite(t).all()
                and t.min() > 0
                and len(t) == (35 if name in ("a0", "a1") else 36)
            )
            assert math.isfinite(float(r["max_error"]))
            yield key, r, t


def surface(dev):
    v = defaultdict(lambda: np.zeros((2, 6, 6)))
    err, values = 0.0, 0
    for f in ("forward", "reverse") if dev else ("h0", "h1"):
        for k, r, t in read(f):
            i, j = map(int, (r["i"], r["j"]))
            assert not v[k][0, i, j]
            v[k][:, i, j] = np.median(t[:12]), np.median(t[12:])
            err = max(err, float(r["max_error"]))
            values += k[1] * k[4]
            assert int(r["bytes"]) <= 4 * k[1] * (k[3] + max(k[3], k[4]))
    assert len(v) == 144 and all(t.min() > 0 for t in v.values())
    print("surface", dev, "absmax", err, "elements", values)
    return v


def fit(v):
    d = np.array([s[0] for k, s in v.items() if k[0] == k[-1] == 0])
    assert len(d) == 24

    def score(c):
        cost = d[:, c, :][:, :, c].min((1, 2)) / d.min((1, 2))
        return (gm(cost), cost.max(), c)

    best = [min(score(c) for c in combinations(range(6), n)) for n in [1, 2, 3]]
    print("palette calibration", best)
    anchor = best[0][-1][0]
    return [anchor] + [s for s in best[-1][-1] if s != anchor]


def cross(s, a):
    o = a[0]
    traces = [(o, o)] + [p for i in a[1:] for p in [(i, o), (o, i)]]
    i = min(a, key=lambda i: s[i, o])
    j = min(a, key=lambda j: s[o, j])
    proposal = i, j
    if proposal not in traces:
        traces.append(proposal)
    return min(traces, key=lambda x: s[x]), traces


def policies(k, v, a):
    s, t = v[k]
    o = a[0]
    win, ids = cross(s, a)
    pivot = v[k[:-1] + (0,)][0]
    desc = lambda x: np.unravel_index(x.argmin(), x.shape)
    p = desc(s)
    best3 = min(((i, j) for i in a for j in a), key=lambda ij: s[ij])
    diag = np.diag(s).argmin()
    mtx = t[np.ix_(a, a)]
    predicted = mtx[:, 0, None] + mtx[None, 0, :] - mtx[0, 0]
    # Exact expectation over a uniformly drawn six-subset of 36 with
    # lexicographic tie breaks. Rank the search window and score on confirmation.
    rank = np.argsort(s.ravel(), kind="stable")
    rand = math.exp(
        sum(
            math.log(t.ravel()[idx]) * math.comb(35 - r, 5) / math.comb(36, 6)
            for r, idx in enumerate(rank[:31])
        )
    )
    return dict(
        full=t[p],
        oracle=t.min(),
        uniform=rand,
        diagonal=t[diag, diag],
        anchor=t[o, o],
        palette=t[best3],
        cross=t[win],
        first5=t[min(ids[:5], key=lambda x: s[x])],
        call_count=len(ids),
        changed=win == ids[-1] and len(ids) > 5,
        both=t[cross(pivot, a)[0]],
        retune=t[desc(pivot)],
        pinned=t[o, min(a, key=lambda j: s[o, j])],
        pinned6=t[o, s[o].argmin()],
        error=np.abs(predicted - mtx).max() / mtx.min(),
        different=p[0] != p[1],
        i=win[0],
        j=win[1],
    )


def external(dev):
    ext = defaultdict(dict)
    for k, r, t in read("external" if dev else "heldexternal"):
        m = r["method"]
        assert m not in ext[k]
        if m == "triton":
            assert int(r["attempts"]) == (6 if k[5] else 12)
        ext[k][m] = np.median(t)
        ext[k][m + "_abs"] = float(r["max_error"])
    assert len(ext) == 144 and all(len(r) == 4 for r in ext.values())
    return ext


def production(dev):
    by = defaultdict(dict)
    total = 0
    for f in ("a0", "a1"):
        for k, r, t in read(f):
            method = r["method"]
            assert method not in by[k]
            by[k][method] = r
            dev[k][method] = np.median(t)
            total += k[1] * k[4]
    assert len(by) == 144 and all(len(d) == 7 for d in by.values())
    print("SDK selections", len(by) * 7, "values", total)
    for c in ("expr", "local", "expert", "both", "grid", "seed", "fixed"):
        rows = [v[c] for v in by.values()]
        get = lambda m: [int(row[m]) for row in rows]
        print(
            c,
            "tried",
            sum(get("attempts")),
            "rejected",
            sum(get("rejected")),
            "outside",
            sum(get("new_trials")),
            sum(get("new_winner")),
            "launches",
            sorted(Counter(get("launches")).items()),
            "space",
            sorted(set(get("proxy_space"))),
            "nplans",
            min(get("nplans")),
            max(get("nplans")),
            "maxerror",
            max(float(x["max_error"]) for x in rows),
        )
    for c in ["expr", "local", "expert", "both"]:
        for k, z in by.items():
            dev[k][c + "_plans"] = int(z[c]["nplans"])
    return by


def live(test):
    L = {}
    for f in ("live0", "live1"):
        for k, r, t in read(f):
            assert k not in L
            ids = [x.split(":")[0] for x in r["tried"].split("|")]
            idx = str(r["i"]) + str(r["j"])
            assert idx in ids
            if k[-1] == 0:
                assert len(ids) in (5, 6)
            else:
                assert len(ids) == 1 and idx == L[k[:-1] + (0,)]["idx"]
            L[k] = dict(idx=idx)
            test[k].update(
                live=np.median(t),
                live_us=int(r["tune_us"]),
                live_abs=float(r["max_error"]),
                live_n=len(ids),
            )
    assert set(L) == set(test)


def summary(rows, x, y, keep=lambda k: True, verbose=True):
    ratios = defaultdict(list)
    for k, r in rows.items():
        if keep(k):
            ratios[k[1:4]].append(math.log(r[x] / r[y]))
    a = np.array([np.mean(ratios[k]) for k in sorted(ratios)])
    assert len(a) == 12
    rng = np.random.default_rng(17)
    boot = rng.choice(a, (10000, 12)).mean(axis=1)
    ci = np.exp(np.quantile(boot, [0.025, 0.975]))
    arr = np.exp(a)
    stats = [
        np.exp(a.mean()),
        *ci,
        np.median(arr),
        np.quantile(arr, 0.9),
        arr.max(),
        np.mean(arr < 1) * 12,
    ]
    if verbose:
        print(x, "/", y, " ".join(f"{i:.5f}" for i in stats))
    return stats


def export(rows, name):
    head = ["pass", "m", "k", "h", "p", "fork", "gate"]
    with (ROOT / (name + ".csv")).open("w") as f:
        w = csv.writer(f)
        w.writerow([*head, *next(iter(rows.values()))])
        for k, v in sorted(rows.items()):
            assert set(v) == set(next(iter(rows.values())))
            w.writerow([*k, *(v[t] for t in next(iter(rows.values())))])


def aggregate(dev, axes):
    v = surface(dev)
    ext = external(dev)
    B = {}
    for k, table in v.items():
        r = policies(k, v, axes)
        if dev:
            r["carry"] = r.pop("both")
        B[k] = {**r, **ext[k]}
    if dev:
        production(B)
    else:
        live(B)
    for f in [None, 0, 1]:
        c = lambda k: f is None or k[5] == f
        sub = [r for k, r in B.items() if c(k)]
        print("development" if dev else "test", "fork", f, "geometric means in us")
        cols = (
            "expr local expert both grid seed fixed full triton inductor"
            if dev
            else "anchor diagonal uniform palette first5 cross both live full triton inductor"
        ).split()
        print(" ".join(f"{x}={gm(r[x] for r in sub):.4f}" for x in cols))
        if dev:
            pairs = "expert/seed both/fixed expert/grid expert/expr both/local expert/triton expert/inductor"
        else:
            pairs = "cross/full cross/diagonal cross/anchor cross/triton cross/inductor live/full live/triton live/inductor"
        for s in pairs.split():
            summary(B, *s.split("/"), keep=c)
        print(
            "offdiag",
            sum(x["different"] for x in sub),
            "extra",
            sum(x["call_count"] == 6 for x in sub),
            "chosen",
            sum(x["changed"] for x in sub),
        )
    if not dev:
        for x, y in [
            ("uniform", "full"),
            ("anchor", "full"),
            ("diagonal", "full"),
            ("palette", "full"),
            ("first5", "full"),
            ("pinned", "pinned6"),
            ("full", "oracle"),
            ("cross", "palette"),
        ]:
            summary(B, x, y)
        for x, y in [
            ("both", "cross"),
            ("both", "full"),
            ("retune", "full"),
            ("live", "full"),
            ("live", "triton"),
        ]:
            summary(B, x, y, lambda k: k[-1] != 0)
        for q in [0, 1, 2]:
            g = [z for k, z in B.items() if k[-1] == q]
            print(
                "live gate",
                q,
                "attempts",
                sum(x["live_n"] for x in g),
                "ms quartiles",
                np.round(
                    np.quantile([v["live_us"] * 0.001 for v in g], [0.25, 0.5, 0.75]), 3
                ),
            )
            summary(B, "live", "full", lambda k: k[-1] == q)
        for r in [0, 1]:
            for x in ["cross", "live"]:
                summary(B, x, "full", lambda k: k[0] == r)
        print(
            "worst cross/full", max((r["cross"] / r["full"], k) for k, r in B.items())
        )
        print("worst live/full", max((r["live"] / r["full"], k) for k, r in B.items()))
        print(
            "residual median p90 max",
            np.round(np.quantile([v["error"] for v in B.values()], [0.5, 0.9, 1]), 5),
        )
    print(
        "peak abs errors",
        [
            (s, max(z[s] for z in B.values()))
            for s in next(iter(B.values()))
            if s.endswith("_abs")
        ],
    )
    export(B, "development" if dev else "test")
    return B


def more():
    # Strong static comparator with access to the same calibration cases.
    from itertools import product

    v = surface(True)
    a = fit(v)
    cells = list(product(sorted(a), repeat=2))

    def score(sub):
        z = [
            min(s[i] for i in sub) / s.min()
            for k, (s, _) in v.items()
            if k[0] == k[6] == 0
        ]
        return gm(z), max(z), sub

    top = min(score(sub) for sub in combinations(cells, 6))
    print("static six", top)
    u = surface(False)
    d = {k: policies(k, u, a) for k in u}
    for k, (s, t) in u.items():
        d[k]["static6"] = t[min(top[2], key=lambda i: s[i])]
    summary(d, "static6", "full")
    summary(d, "cross", "static6")
    live(d)
    print(
        "live proposals",
        sum(z["live_n"] for z in d.values()),
        "median edit us",
        np.median([z["live_us"] for k, z in d.items() if k[-1]]),
    )
    for q in [1, 2]:
        amplitude = []
        for k, (_, t) in u.items():
            if k[-1] != q:
                continue
            b = u[k[:-1] + (0,)][1]
            amplitude.append(np.ptp((t - b)[np.ix_(a, a)]) / t[np.ix_(a, a)].min())
        print("perturbation", q, np.round(np.quantile(amplitude, [0.5, 0.9, 1]), 6))
    for k, r in external(False).items():
        d[k].update(r)
    for p in (0, 1):
        for target in ("triton", "inductor"):
            summary(d, "live", target, lambda k: k[0] == p)
    print(
        "edits reselect different pairs",
        sum(
            (r["i"], r["j"]) != (d[k[:-1] + (0,)]["i"], d[k[:-1] + (0,)]["j"])
            for k, r in d.items()
            if k[-1]
        ),
    )
    for target in ("triton", "inductor"):
        summary(d, "both", target)
    print("timing orders for the same pair")
    for key in ["anchor", "diagonal", "cross", "both"]:
        print(key, gm(z[key] for z in d.values()))


def main():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        h, n = line.split()
        assert hashlib.sha256((ROOT / n).read_bytes()).hexdigest() == h
    axes = fit(surface(True))
    assert axes == list(map(int, (ROOT / "code/palette.txt").read_text().split()))
    aggregate(True, axes)
    aggregate(False, axes)
    support.fusion()
    support.model()
    more()


if __name__ == "__main__":
    main()
