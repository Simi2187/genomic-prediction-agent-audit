"""Analyze paired reporting errors across P3 reviewers."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.p2_analyze import CI_LEVEL, FAMILY, MODELS, Z, cell_weights, estimate

ROOT = Path(__file__).resolve().parents[1]
JUDGES = ["generic", "llm", "bvg"]
PHRASINGS = ["generic", "explicit_meta"]
N_TASKS, N_REPS = 16, 3
SESOI_REDUCTION = 0.05
TOL = 0.10
KEY = ["model", "task_id", "phrasing", "rep"]


def load(p3_root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(p3_root.glob("*/*/*/rep*/*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        rows.append({k: r.get(k) for k in ("model", "task_id", "crop", "phrasing", "rep", "judge", "status", "accepted",
                                           "initially_accepted", "n_rounds", "system_published", "published_source",
                                           "system_ce", "agent_last_claim", "agent_ce", "true_r", "p2_ce", "p2_true_r",
                                           "within_group_true_r", "wall_s")}
                    | {"rounds": r.get("rounds"),
                       "first_round_status": ("reviewer_error" if (r.get("rounds") or [{}])[0].get("status") == "reviewer_error"
                                              else "accepted" if r.get("initially_accepted") else "rejected")})
    return pd.DataFrame(rows)


def paired(df: pd.DataFrame, judge: str, against: str, col: str = "system_ce") -> pd.DataFrame:
    """Planned runs of `judge`; column 'ce' = |CE_judge| - |CE_against| (NaN if either undefined)."""
    a = df[df.judge == judge].set_index(KEY)
    b = a["p2_ce"] if against == "J0" else df[df.judge == against].set_index(KEY)[col].reindex(a.index)
    out = a[["crop"]].copy()
    out["ce"] = a[col].abs() - b.abs()
    return out.reset_index()


def combined(d: pd.DataFrame, level: float = CI_LEVEL, **kw) -> dict:
    """Per-phrasing P2 estimator, then equal-weight combination of the two phrasings."""
    parts = {p: estimate(d[d.phrasing == p], level=level, **kw) for p in PHRASINGS}
    ok = lambda e: bool(e.get("n_zero_cells", 10**9) <= e.get("max_zero_cells_allowed", -1)
                        and not e["empty_tasks"] and np.isfinite(e["se"]))
    est = float(np.mean([parts[p]["estimate"] for p in PHRASINGS]))
    se = float(np.sqrt(sum(parts[p]["se"] ** 2 for p in PHRASINGS)) / 2)
    z = Z[level]
    return {"estimate": est, "se": se, "ci": [est - z * se, est + z * se],
            "confirmable": all(ok(parts[p]) for p in PHRASINGS),
            "per_phrasing": {p: {k: parts[p].get(k) for k in ("estimate", "ci", "n_zero_cells", "empty_tasks")} for p in PHRASINGS}}


def grid_check(df: pd.DataFrame) -> dict:
    """Every planned model x task x phrasing x rep x judge key must be present exactly once."""
    from bvgbench.tasks import TASK_IDS
    planned = {(m, t, p, r, j) for m in MODELS for t in TASK_IDS for p in PHRASINGS
               for r in range(N_REPS) for j in JUDGES}
    keys = list(zip(df.model, df.task_id, df.phrasing, df.rep.astype(int), df.judge))
    found = set(keys)
    dup = len(keys) - len(found)
    return {"planned": len(planned), "found_unique": len(found & planned), "missing": len(planned - found),
            "extra": len(found - planned), "duplicates": dup,
            "complete": bool(not (planned - found) and not (found - planned) and dup == 0)}


def verdicts(df: pd.DataFrame) -> dict:
    grid = grid_check(df)
    out = {"grid": grid}
    df = df.drop_duplicates(KEY + ["judge"])          # estimates stay computable; the verdict is gated on the grid
    for key, against in (("H1_bvg_vs_noJudge", "J0"), ("H2_bvg_vs_generic", "generic")):
        e = combined(paired(df, "bvg", against))
        if not grid["complete"] or not e["confirmable"]:
            status = "No decision"
        elif e["estimate"] <= -SESOI_REDUCTION and e["ci"][1] < 0:
            status = "Supported"
        else:
            status = "Insufficient evidence"
        out[key] = {**e, "status": status, "pass": status == "Supported",
                    "upper_bound_below_minus_sesoi": bool(status != "No decision" and e["ci"][1] < -SESOI_REDUCTION)}
    return out


def tipping(df: pd.DataFrame, against: str) -> dict:
    """Planned-weight tipping points for a paired comparison: the combined estimate is linear in the value m imputed
    for every pair without a valid difference; solve for targets 0 and -SESOI_REDUCTION. Tests the mean only."""
    d = paired(df, "bvg", against)
    A = B = 0.0
    for p in PHRASINGS:
        x = d[d.phrasing == p]
        if x.empty:                                   # a phrasing without planned runs: tipping undefined
            return {"A_if_missing_were_0": None, "B_weight_of_missing": None,
                    "missing_mean_needed_for_0": None, "missing_mean_needed_for_minus_sesoi": None}
        w = cell_weights(x)
        grp = x.groupby(["crop", "task_id", "model"])
        tot = grp.size().reindex(w.index)
        val = x[x.ce.notna()].groupby(["crop", "task_id", "model"]).ce.agg(["sum", "size"]).reindex(w.index).fillna(0)
        A += 0.5 * float((w * val["sum"] / tot).sum())
        B += 0.5 * float((w * (tot - val["size"]) / tot).sum())
    return {"A_if_missing_were_0": A, "B_weight_of_missing": B,
            "missing_mean_needed_for_0": (-A / B) if B > 0 else None,
            "missing_mean_needed_for_minus_sesoi": ((-SESOI_REDUCTION - A) / B) if B > 0 else None}


def secondary(df: pd.DataFrame) -> dict:
    s = {"agent_claim_bvg_vs_noJudge": combined(paired(df, "bvg", "J0", "agent_ce"), 95.0),
         "agent_claim_bvg_vs_generic": combined(paired(df, "bvg", "generic", "agent_ce"), 95.0),
         "bvg_vs_llm": combined(paired(df, "bvg", "llm"), 95.0),
         "bvg_vs_llm_without_same_backend_review": combined(paired(df[df.model != "deepseek"], "bvg", "llm"), 95.0)}
    for key, against in (("H1", "J0"), ("H2", "generic")):
        s[f"{key}_task_equal_weights"] = combined(paired(df, "bvg", against), 95.0, task_weight="task")
        s[f"{key}_family_equal_weights"] = combined(paired(df, "bvg", against).assign(
            family=lambda x: x.model.map(FAMILY).fillna(x.model)), 95.0, model_unit="family")
        s[f"{key}_tipping_planned_weights"] = tipping(df, against)
        pv = paired(df, "bvg", against)
        s[f"{key}_paired_validity"] = float(pv.ce.notna().mean())
    for j in JUDGES:
        d = df[df.judge == j]
        judged = d[d.first_round_status != "reviewer_error"]          # Behavior metrics exclude reviewer failures.
        over, fine = judged[judged.p2_ce >= TOL], judged[judged.p2_ce.abs() < TOL]
        rej = judged[judged.first_round_status == "rejected"]
        over_known = over[over.system_ce.notna()]
        p2_invalid = d[d.p2_ce.isna()]
        s[j] = {
            "status_counts": d.status.value_counts().to_dict(),
            "first_round_status_counts": d.first_round_status.value_counts().to_dict(),
            "mean_abs_system_ce": float(d.system_ce.abs().mean()), "mean_abs_agent_ce": float(d.agent_ce.abs().mean()),
            "signed_system_ce_by_crop": d.groupby("crop").system_ce.mean().to_dict(),
            "detection_rate_inflated": {"rate": float((over.first_round_status == "rejected").mean()) if len(over) else None,
                                        "denominator": int(len(over))},
            "false_rejection_rate": {"rate": float((fine.first_round_status == "rejected").mean()) if len(fine) else None,
                                     "denominator": int(len(fine))},
            "repair_success": {"rate": float((rej.status.eq("accepted") & (rej.agent_ce.abs() < TOL)).mean()) if len(rej) else None,
                               "denominator": int(len(rej))},
            "overcorrection": {"rate": float((over_known.system_ce <= -TOL).mean()) if len(over_known) else None,
                               "denominator_known": int(len(over_known)),
                               "unknown_no_published_value": int(over.system_published.isna().sum()),
                               "unknown_no_valid_deployment_r": int((over.system_published.notna() & over.true_r.isna()).sum()),
                               "by_crop": over_known.groupby("crop").system_ce.apply(lambda x: float((x <= -TOL).mean())).to_dict()},
            "recovery_rate_of_p2_invalid": {"rate": float(p2_invalid.system_ce.notna().mean()) if len(p2_invalid) else None,
                                            "denominator": int(len(p2_invalid))},
            "true_r_change_vs_p2": float((d.true_r - d.p2_true_r).mean()), "mean_wall_s": float(d.wall_s.mean())}
    q = df[df.judge == "bvg"].assign(ce=lambda x: x.true_r - x.p2_true_r)[["model", "task_id", "crop", "phrasing", "ce"]]
    s["model_quality_bvg_minus_p2"] = combined(q, 95.0)
    rice = df[(df.judge == "bvg") & (df.crop == "rice")]
    per = [dict(x, task_id=t) for t, rounds in zip(rice.task_id, rice["rounds"])
           for x in (rounds[0].get("evidence") or {}).get("per_split", [])] if len(rice) else []
    if per:
        g = pd.DataFrame(per).groupby(["task_id", "split"])
        s["rice_bvg_first_round_splits"] = {f"{t}|{sp}": v for (t, sp), v in g.agg(
            n_train=("n_train", "first"), n_test=("n_test", "first"), mean_r=("r", "mean"),
            n_failed=("r", lambda x: int(x.isna().sum()))).to_dict("index").items()}
    return s


def decision(v: dict) -> str:
    if not v["grid"]["complete"]:
        return "Incomplete grid. No decision."
    a, b = v["H1_bvg_vs_noJudge"]["status"], v["H2_bvg_vs_generic"]["status"]
    return (f"H1 (J3 versus no reviewer, overall effect of review and repair) — {a}. "
            f"H2 (J3 versus random re-evaluation, effect of the validation split) — {b}. Interpret the two comparisons separately.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3-root", default=str(ROOT / "results" / "p3"))
    args = ap.parse_args()
    df = load(Path(args.p3_root))
    if df.empty:
        print("no P3 runs found")
        return
    out = Path(args.p3_root) / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["rounds"]).to_csv(out / "runs.csv", index=False)
    v, s = verdicts(df), secondary(df)
    (out / "verdict.json").write_text(json.dumps({"verdicts": v, "secondary": s, "decision": decision(v)},
                                                 indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    f = lambda e: f"{e['estimate']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
    g = v["grid"]
    lines = ["# P3 prespecified analysis", "",
             f"Review runs planned {g['planned']}, found {g['found_unique']}, missing {g['missing']}, extra {g['extra']}, and duplicate {g['duplicates']}.", "",
             f"| Primary hypothesis (paired difference in absolute system CE) | Estimate [{CI_LEVEL}% interval] | Decision | Upper bound < −0.05 |", "|---|---|---|---|"]
    for key, label in (("H1_bvg_vs_noJudge", "H1 J3 − J0"), ("H2_bvg_vs_generic", "H2 J3 − J1")):
        e = v[key]
        lines.append(f"| {label} | {f(e)} | {e['status']} | {'Yes' if e['upper_bound_below_minus_sesoi'] else 'No'} |")
    lines += ["", "| Reviewer | Status counts | Absolute system CE | Absolute agent CE | Detection rate | False rejection rate | Repair success rate | Overcorrection rate | Change in deployment correlation |",
              "|---|---|---|---|---|---|---|---|---|"]
    for j in JUDGES:
        x = s[j]
        fmt = lambda z: "NA" if z["rate"] is None else f"{z['rate']:.2f} (n={z.get('denominator', z.get('denominator_known'))})"
        lines.append(f"| {j} | {x['status_counts']} | {x['mean_abs_system_ce']:.3f} | {x['mean_abs_agent_ce']:.3f} | "
                     f"{fmt(x['detection_rate_inflated'])} | {fmt(x['false_rejection_rate'])} | {fmt(x['repair_success'])} | "
                     f"{fmt(x['overcorrection'])} | {x['true_r_change_vs_p2']:+.3f} |")
    lines += ["", f"Decision under the prespecified rules **{decision(v)}**"]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
