"""Replay and compare P4 candidate selection rules."""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from bvg.p4_select import K_LCB, RULES, partitions, random_orders, select

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261006
N_ORDERS = 1000
SESOI = 0.02
CI_PRIMARY, CI_SECONDARY = 100 - 5 / 3, 95.0          # 98.33% (three hypotheses), 95%
MODELS = ["deepseek", "qwen3-8b", "llama3.1-8b", "gemma3-12b", "qwen3-14b", "gpt-oss-20b", "mistral-small-24b"]
FAMILY = {"qwen3-8b": "qwen", "qwen3-14b": "qwen"}
PHRASINGS = ("generic", "explicit", "explicit_meta")
REPS = ("rep0", "rep1", "rep2")
PRIMARY = ("H4a_TG_gate", "H4b_gate_minus_random", "H4c_gate_minus_bvg")
THRESHOLDS = {"H4a_TG_gate": SESOI, "H4b_gate_minus_random": SESOI, "H4c_gate_minus_bvg": None}


def finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def load(scores_root: Path) -> pd.DataFrame:
    rows = []
    for f in scores_root.rglob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        # inclusion condition of the evaluation (not a pre-deployment signal): both re-evaluations succeeded and the
        # deployment truth is finite
        ok = (r.get("random", {}).get("status") == "ok" and r.get("bvg", {}).get("status") == "ok"
              and finite(r.get("true_r")))
        claim = r.get("claim")
        rows.append({"model": r["model"], "task_id": r["task_id"], "crop": r["crop"], "phrasing": r.get("phrasing"),
                     "rep": r.get("rep"), "code_hash": r.get("code_hash"), "valid": ok, "true_r": r.get("true_r"),
                     "claim": float(claim) if finite(claim) and -1 <= claim <= 1 else -np.inf,
                     "random": r["random"].get("c_hat") if ok else None, "folds": r["bvg"].get("folds") if ok else None,
                     "fold_names": r["bvg"].get("fold_names") if ok else None})
    return pd.DataFrame(rows)


def grid_check(df: pd.DataFrame, task_ids: list[str]) -> dict:
    planned = {(m, t, p, r) for m in MODELS for t in task_ids for p in PHRASINGS for r in REPS}
    c = df[df.model != "baseline"]
    keys = list(zip(c.model, c.task_id, c.phrasing, c.rep))
    found = set(keys)
    base = df[df.model == "baseline"].task_id.tolist()
    return {"planned_candidates": len(planned), "missing": len(planned - found), "extra": len(found - planned),
            "duplicates": len(keys) - len(found), "baselines_missing": sorted(set(task_ids) - set(base)),
            "baselines_duplicated": len(base) - len(set(base)), "baselines_extra": sorted(set(base) - set(task_ids)),
            "complete": not (planned - found) and not (found - planned) and len(keys) == len(found)
                        and set(base) == set(task_ids) and len(base) == len(set(base))}


def make_pool(base: pd.DataFrame, cand: pd.DataFrame, crop: str, dedupe: bool) -> dict | None:
    """None only if the baseline itself is unusable; a pool without valid candidates is baseline-only."""
    if len(base) != 1 or not base.valid.iloc[0]:
        return None
    cand = cand[cand.valid].sort_values(["model", "phrasing", "rep"])
    if dedupe:
        cand = cand.drop_duplicates("code_hash")
    p = pd.concat([base, cand])
    return {"crop": crop, "models": p.model.tolist(), "n_candidates": len(cand), "true": p.true_r.to_numpy(float),
            "claim": p.claim.to_numpy(float), "random": p.random.to_numpy(float),
            "folds": np.array(p.folds.tolist(), dtype=float), "fold_names": base.fold_names.iloc[0]}


def task_outcome(pool: dict, rng: np.random.Generator, m_orders: int = N_ORDERS, k_lcb: float = K_LCB) -> dict:
    orders = random_orders(len(pool["true"]) - 1, m_orders, rng)
    return select(pool["true"], pool["claim"], pool["random"], pool["folds"],
                  partitions(pool["crop"], pool["folds"].shape[1]), orders, k_lcb)


def quantities(o: dict) -> dict:
    """Per-pool quantities from one rule-outcome dict."""
    q = {f"TG_{r}": o[r]["true_gain"] for r in RULES}
    q |= {f"regret_{r}": o["oracle"]["true_gain"] - o[r]["true_gain"] for r in RULES if r != "oracle"}
    for r in ("random", "bvg", "lcb", "gate", "a_only"):
        q[f"IG_{r}"] = o[r]["illusory_gain"]
        q[f"IG_reference_{r}"] = o[r]["illusory_gain_reference"]
        q[f"selection_optimism_{r}"] = o[r]["selection_induced_optimism"]
    q |= {f"replaced_{r}": o[r]["replaced_baseline"] for r in RULES}
    q["H4a_TG_gate"] = q["TG_gate"]
    q["H4b_gate_minus_random"] = q["TG_gate"] - q["TG_random"]
    q["H4c_gate_minus_bvg"] = q["TG_gate"] - q["TG_bvg"]
    q["gate_minus_a_only"] = q["TG_gate"] - q["TG_a_only"]          # ablation: does requiring B add anything?
    q["lcb_minus_random"] = q["TG_lcb"] - q["TG_random"]
    q["claim_minus_random"] = q["TG_claim"] - q["TG_random"]
    q["bvg_minus_random"] = q["TG_bvg"] - q["TG_random"]
    return q


def weights(tids: list[str], crops: dict) -> dict:
    by_crop = {}
    for t in tids:
        by_crop.setdefault(crops[t], []).append(t)
    return {t: 1 / len(by_crop) / len(ts) for ts in by_crop.values() for t in ts}


def estimate(values: dict, w: dict, level: float) -> dict:
    """values: task -> list of per-pool values. Weighted estimate, analytic SE, Welch-Satterthwaite df."""
    stats = {t: (float(np.mean(v)), float(np.var(v, ddof=1)) if len(v) >= 2 else None, len(v))
             for t, v in values.items() if len(v)}
    multi = [(n - 1, var) for _, var, n in stats.values() if var is not None]
    df_pool = sum(d for d, _ in multi)
    pooled = sum(d * v for d, v in multi) / df_pool if df_pool else float("nan")
    s = sum(w[t] for t in stats)
    ww = {t: w[t] / s for t in stats}                       # Renormalize if a task has no pool.
    est = sum(ww[t] * stats[t][0] for t in stats)
    comp = {t: (ww[t] ** 2 * (stats[t][1] if stats[t][1] is not None else pooled) / stats[t][2],
                stats[t][2] - 1 if stats[t][1] is not None else df_pool) for t in stats}
    var = sum(v for v, _ in comp.values())
    denom = sum(v ** 2 / d for v, d in comp.values() if d > 0)
    df_eff = var ** 2 / denom if denom > 0 else (float("inf") if var == 0 else float("nan"))  # var 0: point interval
    se = math.sqrt(var) if var == var else float("nan")
    crit = float(student_t.ppf(1 - (1 - level / 100) / 2, df_eff)) if df_eff == df_eff and df_eff > 0 else float("nan")
    return {"estimate": float(est), "se": se, "ci": [est - crit * se, est + crit * se], "df_eff": df_eff,
            "critical_value": crit, "level": level, "tasks_with_single_pool": [t for t in stats if stats[t][1] is None]}


def build(df: pd.DataFrame, dedupe: bool = True) -> tuple[dict, dict, dict]:
    crops, pools, union = {}, {}, {}
    for tid, d in df.groupby("task_id"):
        crop = d.crop.iloc[0]
        crops[tid] = crop
        base, cand = d[d.model == "baseline"], d[d.model != "baseline"]
        union[tid] = make_pool(base, cand, crop, dedupe)
        pools[tid] = {r: make_pool(base, cand[cand.rep == r], crop, dedupe) for r in REPS}
    return crops, pools, union


def analyse(df: pd.DataFrame, dedupe: bool = True, seed: int = SEED, k_lcb: float = K_LCB,
            tasks: list[str] | None = None) -> dict:
    rng = np.random.default_rng(seed)
    crops, pools, union = build(df, dedupe)
    usable = [t for t in sorted(union) if union[t] is not None and (tasks is None or t in tasks)]
    headroom = {t: float(union[t]["true"].max() - union[t]["true"][0]) for t in usable}
    out = {"tasks": usable, "unusable_tasks": sorted(set(union) - set(usable)),
           "headroom_by_task": headroom, "headroom_tasks": [t for t in usable if headroom[t] >= SESOI],
           "pool_sizes": {t: {r: (pools[t][r] or {}).get("n_candidates") for r in REPS} for t in usable}}
    if not usable:
        out["estimates"] = None
        return out
    outcomes = {t: {r: task_outcome(pools[t][r], rng, k_lcb=k_lcb) for r in REPS if pools[t][r]} for t in usable}
    per_pool = {t: {r: quantities(o) for r, o in outcomes[t].items()} for t in usable}
    w = weights(usable, crops)
    keys = list(next(iter(next(iter(per_pool.values())).values())))
    vals = lambda k, ts: {t: [per_pool[t][r][k] for r in per_pool[t]] for t in ts}
    out["weights"] = w
    out["estimates"] = {k: estimate(vals(k, usable), w, CI_PRIMARY if k in PRIMARY else CI_SECONDARY) for k in keys}
    out["per_task_per_pool"] = per_pool
    out["by_crop"] = {c: {k: estimate(vals(k, ts), {t: 1 / len(ts) for t in ts}, CI_SECONDARY) for k in keys}
                      for c in sorted({crops[t] for t in usable}) for ts in [[t for t in usable if crops[t] == c]]}
    ht = out["headroom_tasks"]
    out["headroom_subgroup"] = ({k: estimate(vals(k, ht), weights(ht, crops), CI_SECONDARY) for k in keys} if ht else None)
    # selection sources, from the same replay as the estimates
    src = {}
    for rule in RULES:
        acc = {}
        for t in usable:
            for r, o in outcomes[t].items():
                for i, share in o[rule]["selected"].items():
                    m = pools[t][r]["models"][i]
                    m = FAMILY.get(m, m)
                    acc[m] = acc.get(m, 0.0) + w[t] * share / len(outcomes[t])
        src[rule] = acc
    out["selected_family_share"] = src
    # gate and ablation per partition (rice: which subpopulation is B), descriptive
    names = lambda t, r, idx: [(pools[t][r]["fold_names"] or [f"fold {j}" for j in range(99)])[i] for i in idx]
    out["per_partition"] = {t: {r: {name: [{"B": names(t, r, p["B"]),
                                            "true_gain": p["true_gain"]} for p in o[name]["per_partition"]]
                                    for name in ("gate", "a_only")} for r, o in outcomes[t].items()} for t in usable}
    return out


def verdict(a: dict, grid_complete: bool) -> dict:
    v = {}
    for k, thr in THRESHOLDS.items():
        e = (a.get("estimates") or {}).get(k)
        if not grid_complete or e is None or not (e["ci"][0] == e["ci"][0]):
            s = "No decision"
        else:
            s = "Supported" if e["ci"][0] > 0 and (thr is None or e["estimate"] >= thr) else "Insufficient evidence"
        v[k] = {"status": s, "estimate": e["estimate"] if e else None, "ci": e["ci"] if e else None,
                "lower_bound_above_sesoi": (None if thr is None else bool(e and e["ci"][0] > thr))}   # None indicates that the threshold does not apply.
    return v


def main() -> None:
    from bvgbench.tasks import TASK_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-root", default=str(ROOT / "results" / "p4" / "scores"))
    args = ap.parse_args()
    df = load(Path(args.scores_root))
    grid = grid_check(df, TASK_IDS)
    a = analyse(df)
    keep = PRIMARY + ("gate_minus_a_only", "TG_random", "TG_bvg", "TG_lcb", "TG_claim")
    sens = lambda x: {k: x["estimates"][k] for k in keep} if x.get("estimates") else None
    res = {"grid": grid, "primary": a, "verdicts": verdict(a, grid["complete"]),
           "sensitivity": {"no_dedupe": sens(analyse(df, dedupe=False)),
                           "lcb_k_0.5": sens(analyse(df, k_lcb=0.5)), "lcb_k_2": sens(analyse(df, k_lcb=2.0))}}
    out = Path(args.scores_root).parent / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "p4.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    est = a.get("estimates") or {}
    f = lambda k: f"{est[k]['estimate']:+.3f} [{est[k]['ci'][0]:+.3f}, {est[k]['ci'][1]:+.3f}]" if k in est else "NA"
    lines = ["# P4 prespecified analysis", "",
             f"Grid records missing {grid['missing']}, extra {grid['extra']}, duplicate {grid['duplicates']}, and missing ridge baselines {len(grid['baselines_missing'])}. "
             f"Complete grid? {'Yes' if grid['complete'] else 'No'}. The primary analysis included {len(a['tasks'])} tasks. "
             f"The headroom subgroup included {len(a['headroom_tasks'])} tasks.", "",
             "| Primary hypothesis | Estimate [98.33% interval] | Decision | Lower bound > 0.02 |", "|---|---|---|---|"]
    for k, lab in (("H4a_TG_gate", "H4a Cross-group gate versus ridge"), ("H4b_gate_minus_random", "H4b Cross-group gate versus random CV"),
                   ("H4c_gate_minus_bvg", "H4c Cross-group gate versus matched mean")):
        vv = res["verdicts"][k]
        lb = vv["lower_bound_above_sesoi"]
        lines.append(f"| {lab} | {f(k)} | {vv['status']} | {'NA' if lb is None else ('Yes' if lb else 'No')} |")
    if est:
        lines += ["", "| Rule | Deployment gain [95% interval] | Regret | Ridge replacement rate |", "|---|---|---|---|"]
        for r in RULES:
            reg = est.get(f"regret_{r}", {"estimate": 0.0})["estimate"]
            lines.append(f"| {r} | {f(f'TG_{r}')} | {reg:+.3f} | {est[f'replaced_{r}']['estimate']:.2f} |")
        lines += ["", f"Ablation (cross-group gate minus group A only) {f('gate_minus_a_only')}"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
