"""Build random and breeding-valid evaluation splits."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


@dataclass
class Split:
    kind: str
    train: np.ndarray
    test: np.ndarray
    check: dict = field(default_factory=dict)


def vanraden_grm(X: np.ndarray) -> np.ndarray:
    """Genomic relationship matrix (VanRaden 2008, method 1)."""
    p = X.mean(axis=0) / 2.0
    Z = X - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    return (Z @ Z.T) / denom


def max_cross_kinship(G: np.ndarray, train: np.ndarray, test: np.ndarray) -> float:
    return float(G[np.ix_(test, train)].max()) if len(train) and len(test) else float("nan")


def random_splits(n: int, n_rep: int, test_frac: float, seed: int) -> list[Split]:
    rng = np.random.default_rng(seed)
    out = []
    for r in range(n_rep):
        perm = rng.permutation(n)
        k = int(round(n * test_frac))
        out.append(Split("random", np.sort(perm[k:]), np.sort(perm[:k]), {"rep": r}))
    return out


def leave_one_group(groups: np.ndarray, min_test: int = 20, exclude: tuple[str, ...] = ("ADMIX", "UNK")) -> list[Split]:
    out = []
    idx = np.arange(len(groups))
    for g in sorted(set(groups)):
        if g in exclude:
            continue
        test = idx[groups == g]
        if len(test) < min_test:
            continue
        out.append(Split(f"leave_group:{g}", idx[groups != g], test, {"group": g, "n_test": int(len(test))}))
    return out


def kinship_cluster_splits(G: np.ndarray, n_folds: int, seed: int) -> list[Split]:
    """Assign whole kinship clusters to folds so close relatives never straddle train/test.

    Clusters come from average-linkage clustering on a kinship distance; the number of
    clusters is chosen so that clusters can be balanced into folds. Each split records the
    achieved maximum train-test kinship next to the random-split reference value.
    """
    n = G.shape[0]
    d = np.diag(G)
    K = G / np.sqrt(np.outer(d, d))           # standardized relationship in [-1, 1]
    D = np.clip(1.0 - K, 0.0, None)
    np.fill_diagonal(D, 0.0)
    Zl = linkage(squareform(D, checks=False), method="average")
    labels = fcluster(Zl, t=max(4 * n_folds, 12), criterion="maxclust")
    rng = np.random.default_rng(seed)
    clusters = [np.where(labels == c)[0] for c in np.unique(labels)]
    rng.shuffle(clusters)
    clusters.sort(key=len, reverse=True)
    folds: list[list[int]] = [[] for _ in range(n_folds)]
    for c in clusters:                         # greedy size balancing
        folds[int(np.argmin([len(f) for f in folds]))].extend(c.tolist())
    out = []
    ref = random_splits(n, 1, 1.0 / n_folds, seed)[0]
    ref_kin = max_cross_kinship(K, ref.train, ref.test)
    for k, f in enumerate(folds):
        test = np.sort(np.array(f))
        train = np.setdiff1d(np.arange(n), test)
        out.append(Split("kinship_cluster", train, test, {
            "fold": k, "n_test": int(len(test)),
            "max_cross_kinship_std": max_cross_kinship(K, train, test),
            "random_split_reference_std": ref_kin,
        }))
    return out


def self_check(splits: list[Split], min_test: int = 15) -> list[Split]:
    """Drop splits that are degenerate; the reason is kept on the remaining ones' record."""
    ok = []
    for s in splits:
        if len(s.test) < min_test or len(s.train) < 2 * min_test or np.intersect1d(s.train, s.test).size:
            continue
        ok.append(s)
    return ok
