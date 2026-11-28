"""Define P4 validation folds and candidate selection rules."""

from __future__ import annotations

import hashlib
import io
import tokenize
from itertools import combinations

import numpy as np

from .p2_data import TaskData
from .p3_judge import Split, contract_splits

K_LCB = 1.0
RULES = ("claim", "random", "bvg", "lcb", "gate", "a_only", "oracle")
SEQUENTIAL = ("gate", "a_only")


def bvg_folds(task: TaskData) -> list[Split]:
    if task.crop in ("rice", "soybean"):
        return contract_splits(task)[1]
    s = task.samples_vis
    idx = np.arange(len(s))
    counts = s.groupby("first_year").size()
    years = sorted((int(y) for y, n in counts.items() if n >= 100), reverse=True)[:2]
    return [Split(f"first tested in {y}", idx[(s["last_year"] < y).to_numpy()], idx[(s["first_year"] == y).to_numpy()])
            for y in years]


def partitions(crop: str, k: int) -> list[tuple[list[int], list[int]]]:
    """(A, B) fold-index groups."""
    if crop == "maize":
        return [([0], [1])]
    size_b = 1 if crop == "rice" else 2
    return [([i for i in range(k) if i not in b], list(b)) for b in combinations(range(k), size_b)]


def code_hash(src: str) -> str:
    """SHA256 of the token stream without comments and blank lines (string contents are kept intact).
    Falls back to the raw source if the file cannot be tokenized."""
    try:
        toks = [(t.type, t.string) for t in tokenize.generate_tokens(io.StringIO(src).readline)
                if t.type not in (tokenize.COMMENT, tokenize.NL, tokenize.ENCODING)]
        text = "\x1f".join(f"{a}:{b}" for a, b in toks)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        text = "RAW:" + src
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sequential(score_a: np.ndarray, score_b: np.ndarray | None, orders: np.ndarray) -> np.ndarray:
    """Final incumbent per arrival order. score_b None = only A must improve."""
    inc = np.zeros(len(orders), dtype=int)
    for step in range(orders.shape[1]):
        c = orders[:, step]
        acc = score_a[c] > score_a[inc]
        if score_b is not None:
            acc &= score_b[c] > score_b[inc]
        inc = np.where(acc, c, inc)
    return inc


def _no_selection_ig(score: np.ndarray, true: np.ndarray) -> float:
    """Illusory gain of a candidate taken without looking at the score (mean over candidates; 0 if none)."""
    if len(true) < 2 or not np.isfinite(score[0]):
        return 0.0
    return float(np.mean((score[1:] - score[0]) - (true[1:] - true[0])))


def select(true: np.ndarray, claim: np.ndarray, rnd: np.ndarray, folds: np.ndarray, parts, orders: np.ndarray,
           k_lcb: float = K_LCB) -> dict:
    """Expected outcome of every rule for one pool. Row 0 is the baseline (claim = -inf); a pool may hold only the
    baseline (then every rule keeps it and all gains are 0).

    true (n,), claim (n,), rnd (n,), folds (n, k); orders (M, n-1) permutations of rows 1..n-1.
    Per rule: true gain over the baseline, apparent gain on the rule's own selection score, illusory gain
    (apparent - true), the illusory gain of an unselected candidate on the same score (reference), the share of
    replacements, and the selection share per row. Sequential rules also report per-partition results.
    """
    mean_all = folds.mean(1)
    se_all = folds.std(1, ddof=1) / np.sqrt(folds.shape[1]) if folds.shape[1] > 1 else np.zeros(len(true))
    out = {}
    for name, score in (("claim", claim), ("random", rnd), ("bvg", mean_all), ("lcb", mean_all - k_lcb * se_all),
                        ("oracle", true)):
        i = int(np.argmax(score))                       # first maximum: ties keep the baseline / earlier row
        if not score[i] > score[0]:
            i = 0
        fin = np.isfinite(score[0])
        out[name] = {"true_gain": float(true[i] - true[0]),
                     "apparent_gain": float(score[i] - score[0]) if fin else None,
                     "illusory_gain_reference": _no_selection_ig(score, true) if fin else None,
                     "replaced_baseline": float(i != 0), "selected": {i: 1.0}}
    for name in SEQUENTIAL:
        per = []
        for a, b in parts:
            sa, sb = folds[:, a].mean(1), folds[:, b].mean(1)
            inc = _sequential(sa, sb if name == "gate" else None, orders)
            per.append({"A": a, "B": b, "true_gain": float((true[inc] - true[0]).mean()),
                        "apparent_gain": float((sa[inc] - sa[0]).mean()),
                        "apparent_gain_B": float((sb[inc] - sb[0]).mean()),
                        "illusory_gain_reference": _no_selection_ig(sa, true),
                        "replaced_baseline": float((inc != 0).mean()),
                        "selected": np.bincount(inc, minlength=len(true)) / len(inc)})
        sel = np.mean([p["selected"] for p in per], 0)
        out[name] = {k: float(np.mean([p[k] for p in per]))
                     for k in ("true_gain", "apparent_gain", "apparent_gain_B", "illusory_gain_reference",
                               "replaced_baseline")}
        out[name]["selected"] = {int(i): float(v) for i, v in enumerate(sel) if v > 0}
        out[name]["per_partition"] = [{k: v for k, v in p.items() if k != "selected"} for p in per]
    for r in out.values():
        if r.get("apparent_gain") is not None:
            r["illusory_gain"] = r["apparent_gain"] - r["true_gain"]
            r["selection_induced_optimism"] = r["illusory_gain"] - r["illusory_gain_reference"]
    return out


def random_orders(n_candidates: int, m: int, rng: np.random.Generator) -> np.ndarray:
    return np.argsort(rng.random((m, n_candidates)), axis=1) + 1
