"""Recompute all latency summaries from measured H20 logs. Python 3.10+."""

from pathlib import Path
from statistics import geometric_mean as gm, median
from itertools import combinations
import json, math, csv, hashlib

ROOT = Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT / "records" / (name + ".json")).read_text())


def us(t):
    return median(sum(t["graph_ns"], [])) / 32000


def num(x):
    return f"{x:.5f}"


def dump(name, data):
    with (ROOT / (name + ".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def summary(rows, *keys):
    for k in keys:
        print(k, num(gm(r[k] for r in rows)), end="   ")
    print()


def index(name):
    return {tuple(c["shape"]): c for c in read(name)["cases"]}


def fusion():
    # Use common confirmation surfaces, joined by ordered cut sets.
    # The winner and the proposed set are fixed by the historical search.
    allrows = []
    for suffix in ["", "_reverse"]:
        old = index("baseline" + suffix)
        new = index("budget" + suffix)
        py = index("pyfusion" + suffix)
        assert old.keys() == new.keys() == py.keys() and len(new) == 9
        for shape, case in new.items():
            ref = old[shape]
            p = py[shape]
            cuts = lambda c, i: tuple(c["trials"][i]["cuts"])
            joint = tuple(case["branch_ids"])
            lat = lambda c: {tuple(t["cuts"]): us(t) for t in c["trials"]}
            costs = lat(case)
            other = lat(ref)
            assert len(costs) == len(case["trials"]) and costs.keys() == other.keys()
            for c in [case, ref]:
                assert c["workspace_limit"] == 4 * sum(shape)
                for t in c["trials"]:
                    assert us(t) == t["graph_median_ns"] / 1000 and t[
                        "workspace_bytes"
                    ] <= 4 * sum(shape)
                    assert len(t["graph_ns"]) == 2
                    assert all(len(g) == 4 * len(costs) for g in t["graph_ns"])
            assert all(us(t) == t["graph_median_ns"] / 1000 for t in p["trials"])
            opt = min(costs.values())
            seed = costs[()]
            # For an ideal selector given a random subset of b-1 nonseed plans,
            # the probability that rank j is best is C(n-j,b-2)/C(n,b-1).
            for k in [2, 4]:
                r = {
                    "order": suffix or "forward",
                    "m": shape[0],
                    "n": shape[1],
                    "K": k,
                    "pool": len(costs),
                    "python4": us(p["trials"][p["winner"]]),
                    "opt": opt,
                    "seed": seed,
                    "pair": costs[joint],
                    "single": min(v for t, v in costs.items() if len(t) <= 1),
                }
                for label, c in [("base", ref), ("probe", case)]:
                    q = next(x for x in c["probes"] if x["budget"] == f"Adaptive({k})")
                    ids = q["ids"]
                    assert len(ids) == len(set(ids)) == k and not cuts(c, ids[0])
                    assert q["winner"] == ids[q["ns"].index(min(q["ns"]))]
                    chosen = cuts(c, q["winner"])
                    pool = [cuts(c, i) for i in ids]
                    best = min(costs[t] for t in pool)
                    r[label] = lat(c)[chosen]
                    r[label + "_direct"] = c["trials"][q["winner"]]["median_ns"] / 1000
                    r[label + "_common"] = costs[chosen]
                    r[label + "_alt"] = other[chosen]
                    r[label + "_coverage"] = best / opt
                    r[label + "_selection"] = costs[chosen] / best
                    r[label + "_joint"] = int(joint in pool)
                    r[label + "_chosen"] = str(chosen)
                    r[label + "_error"] = costs[chosen] / opt
                    assert math.isclose(
                        r[label + "_coverage"] * r[label + "_selection"],
                        r[label + "_error"],
                    )
                values = sorted(v for t, v in costs.items() if t)
                n = len(values)
                mean_log = sum(
                    math.comb(n - j, k - 2)
                    / math.comb(n, k - 1)
                    * math.log(min(seed, v) / opt)
                    for j, v in enumerate(values, 1)
                )
                r["random_oracle"] = math.exp(mean_log)
                assert math.isclose(
                    r["random_oracle"],
                    gm(min(seed, *s) / opt for s in combinations(values, k - 1)),
                )
                r["ratio"] = r["probe"] / r["base"]
                r["common_ratio"] = r["probe_common"] / r["base_common"]
                r["alt_ratio"] = r["probe_alt"] / r["base_alt"]
                r["direct_ratio"] = r["probe_direct"] / r["base_direct"]
                r["best_single"] = r["single"] / opt
                r["seed_pair"] = min(seed, costs[joint]) / opt
                # Two-trial controls with perfect selection, each conditional on the seed.
                if k == 2:
                    pairs = [v for t, v in costs.items() if len(t) == 2]
                    multi = [v for t, v in costs.items() if len(t) >= 2]
                    assert len(pairs) == 3 and len(multi) in [3, 6]
                    assert set(t for t in costs if len(t) == 2) == {
                        (5, 10),
                        (4, 10),
                        (5, 9),
                    }
                    assert joint == (5, 10)
                    for name, vs in [("uniform_pair", pairs), ("uniform_multi", multi)]:
                        r[name] = gm(min(seed, v) / opt for v in vs)
                    for batch in (0, 1):
                        rates = {
                            tuple(t["cuts"]): median(t["graph_ns"][batch]) / 32000
                            for t in case["trials"]
                        }
                        # Keep historical winners. Score them on one input batch at a time.
                        winners = []
                        for c in (ref, case):
                            q = next(
                                x for x in c["probes"] if x["budget"] == "Adaptive(2)"
                            )
                            winners.append(cuts(c, q["winner"]))
                        r[f"batch_{batch}"] = rates[winners[1]] / rates[winners[0]]
                allrows.append(r)
        for k in [2, 4]:
            rows = [
                r
                for r in allrows
                if r["order"] == (suffix or "forward") and r["K"] == k
            ]
            print(
                "Fusion",
                suffix or "forward",
                k,
                "joint",
                sum(r["base_joint"] for r in rows),
                sum(r["probe_joint"] for r in rows),
            )
            summary(
                rows,
                "base",
                "probe",
                "python4",
                "opt",
                "ratio",
                "common_ratio",
                "alt_ratio",
                "direct_ratio",
            )
            summary(
                rows,
                "base_coverage",
                "base_selection",
                "probe_coverage",
                "probe_selection",
                "random_oracle",
                "best_single",
                "seed_pair",
            )
            if k == 2:
                summary(rows, "uniform_pair", "uniform_multi", "batch_0", "batch_1")
                R, D, J = (
                    gm(r[k] for r in rows)
                    for k in ["random_oracle", "uniform_pair", "probe_coverage"]
                )
                print(
                    "Pair-only share of log improvement (%)",
                    num(100 * math.log(R / D) / math.log(R / J)),
                )
                assert sum(r["probe_chosen"] == "(5, 10)" for r in rows) == 7
    dump("fusion", allrows)
    # Match by shape, since execution order was reversed.
    ratios = [
        gm(r["ratio"] for r in allrows if (r["m"], r["n"]) == s and r["K"] == 2)
        for s in new
    ]
    loo = [gm(ratios[:i] + ratios[i + 1 :]) for i in range(9)]
    print(
        "Fusion K=2 paired order GM",
        num(gm(ratios)),
        "LOO",
        num(min(loo)),
        num(max(loo)),
    )
    print(
        "Distinct shapes and partitions per order:",
        sum(r["pool"] for r in allrows[:18:2]),
    )
    return allrows


def model():
    for key in ["torch", "vllm"]:
        d = read(key)
        m = d["validation"]["rust_triton"]
        assert d["valid"] and m["tokens_match"] and m["cuda_gate_submissions"] == 192
        assert m["calls_per_layer"] == [32] * 6
        print(
            key,
            "maximum absolute error",
            m.get("max_abs_logit_error", m.get("max_abs_selected_logprob_error")),
        )
        for name, z in d["timings"].items():
            x = (
                [v["total_ms"] for v in z["samples"]]
                if key == "torch"
                else z["request_ms"]
            )
            assert len(x) == 21
            print(
                name,
                round(median(x), 3),
                round(median(abs(y - median(x)) for y in x), 3),
            )
