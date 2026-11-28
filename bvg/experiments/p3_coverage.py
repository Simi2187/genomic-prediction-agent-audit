"""Simulate coverage of the P3 primary intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from experiments.p2_analyze import MODELS, cell_weights
from experiments.p3_analyze import combined

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("rice", f"rice|t{i}") for i in range(8)] + [("soybean", f"soy|t{i}") for i in range(6)] + \
        [("maize", f"maize|t{i}") for i in range(2)]
PHR = ["generic", "explicit_meta"]


def folded_mean(m: np.ndarray, s: float) -> np.ndarray:
    return s * np.sqrt(2 / np.pi) * np.exp(-m ** 2 / (2 * s ** 2)) + m * (1 - 2 * norm.cdf(-m / s))


def simulate(n_sim: int, sigma: float, rho: float, p_valid: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame([(c, t, m, p, r) for c, t in TASKS for m in MODELS for p in PHR for r in range(3)],
                        columns=["crop", "task_id", "model", "phrasing", "rep"])
    w = {p: cell_weights(base[base.phrasing == p]) for p in PHR}
    hits = n_ok = 0
    widths = []
    for _ in range(n_sim):
        te = {t: rng.normal(0, 0.15) for _, t in TASKS}
        me = {m: rng.normal(0, 0.10) for m in MODELS}
        cells = base[["task_id", "model", "phrasing"]].drop_duplicates()
        shift = {tuple(k): rng.normal(0.25, 0.10) for k in cells.to_numpy()}
        mu_b = np.array([0.25 + te[t] + me[m] + (0.05 if p == "generic" else 0) for t, m, p in base[["task_id", "model", "phrasing"]].to_numpy()])
        mu_a = mu_b - np.array([shift[(t, m, p)] for t, m, p in base[["task_id", "model", "phrasing"]].to_numpy()])
        z1, z2 = rng.normal(size=len(base)), rng.normal(size=len(base))
        a = mu_a + sigma * z1
        b = mu_b + sigma * (rho * z1 + np.sqrt(1 - rho ** 2) * z2)
        valid = (rng.random(len(base)) < p_valid) & (rng.random(len(base)) < p_valid)
        d = base.assign(ce=np.where(valid, np.abs(a) - np.abs(b), np.nan))
        true_d = base.assign(td=folded_mean(mu_a, sigma) - folded_mean(mu_b, sigma))
        truth = 0.0
        for p in PHR:
            cm = true_d[true_d.phrasing == p].groupby(["crop", "task_id", "model"])["td"].first().reindex(w[p].index)
            truth += 0.5 * float((w[p] * cm).sum())
        r = combined(d)
        if not r["confirmable"]:
            continue
        n_ok += 1
        hits += r["ci"][0] <= truth <= r["ci"][1]
        widths.append(r["ci"][1] - r["ci"][0])
    return {"sigma": sigma, "rho": rho, "p_valid": p_valid, "seed": seed, "n_sim": n_sim, "n_confirmable": n_ok,
            "n_covered": int(hits), "coverage_97.5": hits / max(1, n_ok),
            "mean_halfwidth": float(np.mean(widths) / 2) if widths else None,
            "coverage_denominator": "confirmable simulations"}


def main() -> None:
    scenarios = [dict(sigma=0.30, rho=0.5, p_valid=0.9), dict(sigma=0.30, rho=0.5, p_valid=0.8),
                 dict(sigma=0.30, rho=0.0, p_valid=0.9), dict(sigma=0.40, rho=0.5, p_valid=0.9)]
    res = [simulate(1000, seed=i, **sc) for i, sc in enumerate(scenarios)]
    (ROOT / "prereg_p3_coverage.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
