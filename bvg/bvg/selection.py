"""Apply the score-based and paired-improvement selection rules."""

from __future__ import annotations

import numpy as np
from scipy import stats

VIEW_SPLITS = {"s1": ("s1",), "bvg": ("grp", "kin"), "bvg_kin": ("kin",)}


def paired_diffs(child: dict, ref: dict, view: str) -> np.ndarray:
    """child/ref: ``splits`` dicts from score_predictions (possibly concatenated over scenarios)."""
    parts = [np.asarray(child[k]) - np.asarray(ref[k]) for k in VIEW_SPLITS[view]]
    return np.concatenate(parts) if parts else np.array([])


def decide(diffs: np.ndarray, rule: str, alpha: float = 0.1) -> dict:
    n = diffs.size
    mean = float(diffs.mean()) if n else float("nan")
    if n >= 2 and diffs.std(ddof=1) > 0:
        se = diffs.std(ddof=1) / np.sqrt(n)
        lb = float(mean - stats.t.ppf(1 - alpha, n - 1) * se)
    else:
        lb = mean
    accept = mean > 0 if rule == "raw" else lb > 0
    return {"mean_diff": mean, "lower_bound": lb, "n": int(n), "accept": bool(accept)}


def concat_splits(per_scenario: list[dict]) -> dict:
    """Concatenate per-split score lists across scenarios (same order for all candidates)."""
    out: dict[str, list[float]] = {}
    for s in per_scenario:
        for k, v in s["splits"].items():
            out.setdefault(k, []).extend(v)
    return out
