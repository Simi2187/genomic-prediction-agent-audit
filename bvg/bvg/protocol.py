"""Define P1 tasks and evaluation views."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .splits import Split, kinship_cluster_splits, leave_one_group, random_splits, self_check, vanraden_grm

VIEWS = ("s1", "grp", "kin", "truth")


@dataclass
class Scenario:
    trait: str
    target: str
    dev_idx: np.ndarray      # indices into the full panel
    target_idx: np.ndarray
    y: np.ndarray            # phenotype for the full panel (nan where missing)
    s1: list[Split]
    bvg: list[Split]

    @property
    def name(self) -> str:
        return f"{self.trait}|{self.target}"


def make_scenario(X: np.ndarray, subpop: np.ndarray, y: np.ndarray, trait: str, target: str,
                  seed: int, n_random: int = 5, test_frac: float = 0.2, n_kin_folds: int = 5,
                  n_kin_repeats: int = 2) -> Scenario:
    has_y = ~np.isnan(y)
    target_idx = np.where(has_y & (subpop == target))[0]
    dev_idx = np.where(has_y & (subpop != target))[0]
    s1 = random_splits(len(dev_idx), n_random, test_frac, seed)
    G = vanraden_grm(X[dev_idx])
    bvg = leave_one_group(subpop[dev_idx])
    for r in range(n_kin_repeats):
        bvg += kinship_cluster_splits(G, n_kin_folds, seed + 1000 * r)
    return Scenario(trait, target, dev_idx, target_idx, y, s1, self_check(bvg))


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or np.std(a) == 0 or np.std(b) == 0 or not np.all(np.isfinite(b)):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _view_of(split: Split) -> str:
    return "grp" if split.kind.startswith("leave_group") else "kin"


def split_jobs(sc: Scenario) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """All (view, train, test) jobs in full-panel indices; test phenotypes are not included."""
    jobs = [("s1", sc.dev_idx[s.train], sc.dev_idx[s.test]) for s in sc.s1]
    jobs += [(_view_of(s), sc.dev_idx[s.train], sc.dev_idx[s.test]) for s in sc.bvg]
    jobs.append(("truth", sc.dev_idx, sc.target_idx))
    return jobs


def score_predictions(sc: Scenario, jobs, preds: list[np.ndarray | None]) -> dict:
    """Per-split Pearson r for every view, plus summary means.

    Returned keys: ``splits`` (dict view -> list of r, in job order), ``failed_jobs``,
    ``<view>_mean`` for s1/grp/kin/truth, and ``bvg_mean`` (grp + kin pooled).
    """
    per: dict[str, list[float]] = {v: [] for v in VIEWS}
    failed = 0
    for (view, _tr, te), p in zip(jobs, preds):
        if p is None or len(p) != len(te):
            failed += 1
            per[view].append(0.0)
            continue
        per[view].append(pearson(sc.y[te], np.asarray(p, dtype=float)))
    out = {"splits": per, "failed_jobs": failed}
    for v in VIEWS:
        out[f"{v}_mean"] = float(np.mean(per[v])) if per[v] else float("nan")
    out["bvg_mean"] = float(np.mean(per["grp"] + per["kin"]))
    return out
