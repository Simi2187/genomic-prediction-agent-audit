"""Simulate P4 interval coverage and decision probabilities."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.p4_analyze import CI_PRIMARY, PRIMARY, THRESHOLDS, estimate, quantities, task_outcome, weights

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("rice", 3)] * 8 + [("soybean", 5)] * 6 + [("maize", 2)] * 2
BASE = {"n": 21, "mu": 0.0, "tau": 0.04, "sd_u": 0.02, "sd_e": 0.12, "sd_v": 0.03, "kappa": 0.0}
SCENARIOS = [
    BASE,                                                            # 0-3 coverage block
    BASE | {"sd_e": 0.20},
    BASE | {"n": 10},
    BASE | {"mu": -0.02, "tau": 0.03, "sd_u": 0.04},
    BASE | {"kappa": 0.10},                                          # 4-7 H4b near 0, 0.01, 0.02, 0.03
    BASE | {"kappa": 0.16},
    BASE | {"tau": 0.05, "kappa": 0.24},
    BASE | {"tau": 0.06, "kappa": 0.30},
    BASE | {"mu": -0.01},                                            # 8-10 H4a near 0.02, 0.01, 0
    BASE | {"mu": -0.02},
    BASE | {"mu": -0.03},
]


def baseline(sc: dict, crop: str, k: int, rng: np.random.Generator) -> dict:
    sd_e = sc["sd_e"] * (1.5 if crop == "rice" else 1.0)
    return {"true": 0.30, "folds": 0.30 + rng.normal(0, sc["sd_u"]) + rng.normal(0, sd_e, k),
            "random": 0.30 + 0.3 + sc["kappa"] * rng.normal() + rng.normal(0, sc["sd_v"])}


def draw_pool(sc: dict, crop: str, k: int, base: dict, rng: np.random.Generator) -> dict:
    n = sc["n"]
    true = 0.30 + rng.normal(sc["mu"], sc["tau"], n)
    sd_e = sc["sd_e"] * (1.5 if crop == "rice" else 1.0)
    folds = true[:, None] + rng.normal(0, sc["sd_u"], (n, 1)) + rng.normal(0, sd_e, (n, k))
    rnd = true + 0.3 + sc["kappa"] * rng.normal(0, 1, n) + rng.normal(0, sc["sd_v"], n)
    return {"crop": crop, "true": np.r_[base["true"], true], "claim": np.r_[-np.inf, rnd + 0.05],
            "random": np.r_[base["random"], rnd], "folds": np.vstack([base["folds"], folds])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--truth-pools", type=int, default=1500)
    ap.add_argument("--orders", type=int, default=1000)
    ap.add_argument("--scenarios", type=int, nargs="*", default=None)
    args = ap.parse_args()
    tids = [f"t{i}" for i in range(len(TASKS))]
    w = weights(tids, {t: c for t, (c, _) in zip(tids, TASKS)})
    results = []
    for s, sc in enumerate(SCENARIOS):
        if args.scenarios is not None and s not in args.scenarios:
            continue
        t0 = time.time()
        rng = np.random.default_rng(1000 + s)                         # baselines and estimand: seed 1000 + s
        bases = {t: baseline(sc, c, k, rng) for t, (c, k) in zip(tids, TASKS)}
        truth = {t: {key: float(np.mean(v)) for key, v in zip(PRIMARY, zip(*[
            [quantities(task_outcome(draw_pool(sc, c, k, bases[t], rng), rng, args.orders))[key] for key in PRIMARY]
            for _ in range(args.truth_pools)]))} for t, (c, k) in zip(tids, TASKS)}
        estimand = {key: sum(w[t] * truth[t][key] for t in tids) for key in PRIMARY}
        rng = np.random.default_rng(2000 + s)                         # simulated studies: seed 2000 + s
        cover = {k: 0 for k in PRIMARY}
        passed = {k: 0 for k in PRIMARY}
        half, dfs = {k: [] for k in PRIMARY}, []
        for _ in range(args.reps):
            per = {t: [quantities(task_outcome(draw_pool(sc, c, k, bases[t], rng), rng, args.orders)) for _ in range(3)]
                   for t, (c, k) in zip(tids, TASKS)}
            for key in PRIMARY:
                e = estimate({t: [q[key] for q in per[t]] for t in tids}, w, CI_PRIMARY)
                cover[key] += e["ci"][0] <= estimand[key] <= e["ci"][1]
                thr = THRESHOLDS[key]
                passed[key] += e["ci"][0] > 0 and (thr is None or e["estimate"] >= thr)
                half[key].append((e["ci"][1] - e["ci"][0]) / 2)
                if key == PRIMARY[0]:
                    dfs.append(e["df_eff"])
        results.append({"scenario_index": s, "scenario": sc, "seeds": [1000 + s, 2000 + s], "reps": args.reps,
                        "orders": args.orders, "truth_pools_per_task": args.truth_pools, "nominal": CI_PRIMARY,
                        "estimand": estimand, "coverage": {k: cover[k] / args.reps for k in PRIMARY},
                        "p_judged_true": {k: passed[k] / args.reps for k in PRIMARY},
                        "mean_half_width": {k: float(np.mean(half[k])) for k in PRIMARY},
                        "median_df_eff": float(np.median(dfs)), "seconds": round(time.time() - t0)})
        print(json.dumps(results[-1]), flush=True)
    out = ROOT / "prereg_p4_coverage.json"
    old = json.loads(out.read_text()) if args.scenarios is not None and out.exists() else []
    keep = [r for r in old if isinstance(r, dict) and r.get("scenario_index") not in {x["scenario_index"] for x in results}]
    out.write_text(json.dumps(sorted(keep + results, key=lambda r: r["scenario_index"]), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
