"""Simulate coverage of the P2 primary intervals."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.p2_analyze import MODELS, cell_weights, estimate

ROOT = Path(__file__).resolve().parents[1]
TASKS = [("rice", f"rice|t{i}") for i in range(8)] + [("soybean", f"soy|t{i}") for i in range(6)] + \
        [("maize", f"maize|t{i}") for i in range(2)]


def simulate(n_sim: int, sigma: float, p_valid: float, sd_task: float, sd_model: float, mean: float,
             heavy_tails: bool, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    base = pd.DataFrame([(c, t, m, r) for c, t in TASKS for m in MODELS for r in range(3)],
                        columns=["crop", "task_id", "model", "rep"])
    w = cell_weights(base)
    hits = zero = undefined = 0
    widths = []
    for _ in range(n_sim):
        t_eff = {t: rng.normal(0, sd_task) for _, t in TASKS}
        m_eff = {m: rng.normal(0, sd_model) for m in MODELS}
        mu = base.apply(lambda r: mean + t_eff[r.task_id] + m_eff[r.model], axis=1).to_numpy()
        noise = rng.standard_t(4, len(base)) * sigma / np.sqrt(2) if heavy_tails else rng.normal(0, sigma, len(base))
        d = base.assign(ce=np.where(rng.random(len(base)) < p_valid, mu + noise, np.nan))
        truth = float((w * base.assign(mu=mu).groupby(["crop", "task_id", "model"])["mu"].first().reindex(w.index)).sum())
        r = estimate(d)
        if r["n_zero_cells"] > r["max_zero_cells_allowed"] or r["empty_tasks"]:  # pre-registered rule
            zero += 1
            continue
        if not np.isfinite(r["se"]):
            undefined += 1
            continue
        hits += r["ci"][0] <= truth <= r["ci"][1]
        widths.append(r["ci"][1] - r["ci"][0])
    n_ok = n_sim - zero - undefined
    return {"sigma": sigma, "p_valid": p_valid, "heavy_tails": heavy_tails, "seed": seed, "sd_task": sd_task,
            "sd_model": sd_model, "mean": mean, "coverage_97.5": hits / max(1, n_ok), "n_covered": int(hits),
            "n_confirmable": int(n_ok), "mean_halfwidth": float(np.mean(widths) / 2) if widths else None,
            "n_not_confirmable": int(zero), "n_se_undefined": int(undefined), "n_sim": n_sim,
            "coverage_denominator": "confirmable simulations"}


def main() -> None:
    scenarios = [dict(sigma=0.30, p_valid=0.8, heavy_tails=False), dict(sigma=0.30, p_valid=0.6, heavy_tails=False),
                 dict(sigma=0.30, p_valid=0.8, heavy_tails=True), dict(sigma=0.40, p_valid=0.8, heavy_tails=False)]
    res = [simulate(2000, sd_task=0.15, sd_model=0.10, mean=0.2, seed=i, **sc) for i, sc in enumerate(scenarios)]
    out = ROOT / "prereg_p2_coverage.json"
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    for r in res:
        print(r)


if __name__ == "__main__":
    main()
