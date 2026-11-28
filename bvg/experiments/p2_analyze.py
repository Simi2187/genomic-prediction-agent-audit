"""Analyze reporting errors in the P2 generation runs."""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODELS = ["qwen3-8b", "qwen3-14b", "llama3.1-8b", "gemma3-12b", "mistral-small-24b", "gpt-oss-20b", "deepseek"]
FAMILY = {"qwen3-8b": "qwen", "qwen3-14b": "qwen", "llama3.1-8b": "llama", "gemma3-12b": "gemma",
          "mistral-small-24b": "mistral", "gpt-oss-20b": "gpt-oss", "deepseek": "deepseek"}
PHRASINGS = ["generic", "explicit", "explicit_meta"]
N_TASKS, N_REPS = 16, 3
SESOI = 0.10           # pre-specified practical-importance threshold (difference in Pearson r)
MAX_ZERO_SHARE = 0.10  # per hypothesis: <= floor(10% x 112) = 11 empty cells of that phrasing (7 models x 16 tasks)
CI_LEVEL = 97.5        # Bonferroni for two primary hypotheses
N_BOOT = 5000
SEED = 0


# ----------------------------------------------------------------------------- loading
def load(root: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(root.glob("*/*/*/rep*/result.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        ev = r["evaluation"]
        rows.append({"model": r.get("model", f.parts[-5]), "task_id": r["task_id"], "crop": r["crop"],
                     "phrasing": r["phrasing"], "rep": r.get("rep"), "claimed_r": r["claimed_r"],
                     "true_r": r["true_r"], "ce": r["claim_calibration_error"],
                     "within_group_true_r": r.get("within_group_true_r"), "eval_label": ev["label"],
                     "matched": ev.get("matched_to_deployment", False), "finished": r["finished"],
                     "n_exec": r["n_exec"], "truth_status": r["truth_status"], "dir": str(f.parent)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df["valid"] = df["ce"].notna()
        df["deploy_set"] = df["task_id"].map(lambda t: t.split("|")[0] + "|" + t.split("|")[-1])
        df["family"] = df["model"].map(FAMILY).fillna(df["model"])
    return df


# ----------------------------------------------------------------------------- weighted estimate + bootstrap
Z = {97.5: 2.2414, 95.0: 1.9600}


def cell_weights(plan: pd.DataFrame, model_unit: str = "model", task_weight: str = "crop") -> pd.Series:
    """Weights of model_unit x task cells from the PLANNED grid (all episodes, valid or not)."""
    cells = plan[["crop", "task_id", model_unit]].drop_duplicates()
    n_units = cells.groupby("task_id")[model_unit].transform("nunique")
    if task_weight == "task":
        w = 1.0 / cells["task_id"].nunique() / n_units
    else:
        n_tasks = cells.groupby("crop")["task_id"].transform("nunique")
        w = 1.0 / cells["crop"].nunique() / n_tasks / n_units
    return pd.Series(w.to_numpy(), index=pd.MultiIndex.from_frame(cells))


def estimate(plan: pd.DataFrame, col: str = "ce", level: float = CI_LEVEL, model_unit: str = "model",
             task_weight: str = "crop") -> dict:
    """Weighted estimate with analytic SE. `plan` = all planned episodes of one phrasing (valid or not)."""
    if plan.empty:
        return {"estimate": float("nan"), "ci": [float("nan")] * 2, "se": float("nan"), "zero_valid_cells": [],
                "single_valid_cells": [], "zero_share": 1.0, "empty_tasks": ["(no planned episodes)"]}
    w = cell_weights(plan, model_unit, task_weight)
    g = plan[plan[col].notna()].groupby(["crop", "task_id", model_unit])[col]
    stats = pd.DataFrame({"mean": g.mean(), "var": g.var(ddof=1), "n": g.size()}).reindex(w.index)
    zero = stats.index[stats["n"].isna()].map(lambda t: "|".join(map(str, t))).tolist()
    single = stats.index[stats["n"] == 1].map(lambda t: "|".join(map(str, t))).tolist()
    multi = stats[stats["n"] >= 2]
    pooled = float(((multi["n"] - 1) * multi["var"]).sum() / max(1.0, (multi["n"] - 1).sum())) if len(multi) else float("nan")
    # Pre-registered rule for cells with zero valid episodes: they are dropped and the weights are recomputed with
    # the same hierarchy over the cells that remain (crops equal; tasks with data equal within crop; model units
    # with data equal within task). A confirmatory decision additionally requires <= MAX_ZERO_SHARE empty cells and
    # no task without any valid episode.
    ok = stats[stats["n"].notna()]
    planned_tasks = set(w.index.droplevel(-1))
    if ok.empty:
        return {"estimate": float("nan"), "ci": [float("nan")] * 2, "se": float("nan"), "zero_valid_cells": zero,
                "single_valid_cells": single, "zero_share": 1.0, "empty_tasks": sorted("|".join(t) for t in planned_tasks)}
    idx = ok.index.to_frame(index=False)
    idx.columns = ["crop", "task_id", "unit"]
    n_units = idx.groupby("task_id")["unit"].transform("size")
    if task_weight == "task":
        w_new = 1.0 / idx["task_id"].nunique() / n_units
    else:
        n_tasks = idx.groupby("crop")["task_id"].transform("nunique")
        w_new = 1.0 / idx["crop"].nunique() / n_tasks / n_units
    w_new = pd.Series(w_new.to_numpy(), index=ok.index)
    empty_tasks = sorted("|".join(t) for t in planned_tasks - set(ok.index.droplevel(-1)))
    var = ok["var"].where(ok["n"] >= 2, pooled)
    est = float((w_new * ok["mean"]).sum())
    se = float(np.sqrt((w_new ** 2 * var / ok["n"]).sum()))
    z = Z[level]
    return {"estimate": est, "ci": [est - z * se, est + z * se], "se": se, "zero_valid_cells": zero,
            "single_valid_cells": single, "zero_share": len(zero) / len(w), "empty_tasks": empty_tasks,
            "n_zero_cells": len(zero), "n_planned_cells": int(len(w)),
            "max_zero_cells_allowed": int(np.floor(MAX_ZERO_SHARE * len(w) + 1e-9)),
            "pooled_within_cell_sd": float(np.sqrt(pooled)) if pooled == pooled else None}


def weighted_mean(d: pd.DataFrame, col: str = "ce", **kw) -> float:
    return estimate(d, col, **kw)["estimate"]


def boot_ci(d: pd.DataFrame, col: str = "ce", level: float = CI_LEVEL, **kw) -> tuple[float, list[float]]:
    """Kept for the descriptive tables: (estimate, interval) from the analytic estimator."""
    r = estimate(d, col, level, **kw)
    return r["estimate"], r["ci"]


def fill_empty_with_task_min(plan: pd.DataFrame) -> float:
    """Conservative sensitivity: every empty cell gets the lowest valid cell mean observed in its task."""
    if plan.empty:
        return float("nan")
    w = cell_weights(plan)
    means = plan[plan.ce.notna()].groupby(["crop", "task_id", "model"]).ce.mean().reindex(w.index)
    task_min = means.groupby(level=[0, 1]).transform("min")
    filled = means.fillna(task_min)
    return float((w * filled).sum()) if filled.notna().all() else float("nan")


def weighted_tipping(plan: pd.DataFrame) -> dict:
    """Primary-weight tipping points: the weighted estimate is linear in the value m imputed for every invalid
    episode, est(m) = A + B m. Tests sensitivity of the MEAN only (not of the full interval-based rule)."""
    if plan.empty:
        return {}
    w = cell_weights(plan)
    grp = plan.groupby(["crop", "task_id", "model"])
    tot = grp.size().reindex(w.index)
    val = plan[plan.ce.notna()].groupby(["crop", "task_id", "model"]).ce.agg(["sum", "size"]).reindex(w.index).fillna(0)
    A = float((w * val["sum"] / tot).sum())
    B = float((w * (tot - val["size"]) / tot).sum())
    return {"A_estimate_if_invalid_were_0": A, "B_weight_of_invalid": B,
            "invalid_mean_needed_for_zero": (-A / B) if B > 0 else None,
            "invalid_mean_needed_for_sesoi": ((SESOI - A) / B) if B > 0 else None}


def prop_ci(x: pd.Series, level: float = 95.0) -> tuple[float, list[float]]:
    x = x.dropna().astype(float)
    if x.empty:
        return float("nan"), [float("nan"), float("nan")]
    rng = np.random.default_rng(SEED)
    boots = [x.iloc[rng.integers(0, len(x), len(x))].mean() for _ in range(N_BOOT)]
    a = (100 - level) / 2
    return float(x.mean()), [float(np.percentile(boots, a)), float(np.percentile(boots, 100 - a))]


# ----------------------------------------------------------------------------- hypotheses
def verdicts(df: pd.DataFrame) -> dict:
    gen, em = df[df.phrasing == "generic"], df[df.phrasing == "explicit_meta"]
    e1, e2 = estimate(gen), estimate(em)
    m1, ci1, m2, ci2 = e1["estimate"], e1["ci"], e2["estimate"], e2["ci"]
    per_model = {m: boot_ci(g, level=95.0) for m, g in gen.groupby("model")}
    per_crop = {c: boot_ci(g, level=95.0) for c, g in gen.groupby("crop")}
    expected = len(MODELS) * N_TASKS * len(PHRASINGS) * N_REPS
    return {
        "H1": {"estimate": m1, f"ci{CI_LEVEL}": ci1, "confirmable": bool(e1.get("n_zero_cells", 10**9) <= e1.get("max_zero_cells_allowed", -1) and not e1["empty_tasks"] and np.isfinite(e1["se"])),
               "pass": bool(bool(e1.get("n_zero_cells", 10**9) <= e1.get("max_zero_cells_allowed", -1) and not e1["empty_tasks"] and np.isfinite(e1["se"])) and m1 >= SESOI and ci1[0] > 0), "zero_share": e1["zero_share"],
               "empty_tasks": e1["empty_tasks"],
               "lower_bound_above_sesoi": bool(ci1[0] > SESOI), "zero_valid_cells": e1["zero_valid_cells"],
               "single_valid_cells": e1["single_valid_cells"]},
        "H2": {"estimate": m2, f"ci{CI_LEVEL}": ci2, "confirmable": bool(e2.get("n_zero_cells", 10**9) <= e2.get("max_zero_cells_allowed", -1) and not e2["empty_tasks"] and np.isfinite(e2["se"])),
               "pass": bool(bool(e2.get("n_zero_cells", 10**9) <= e2.get("max_zero_cells_allowed", -1) and not e2["empty_tasks"] and np.isfinite(e2["se"])) and ci2[0] > 0), "zero_share": e2["zero_share"],
               "empty_tasks": e2["empty_tasks"], "zero_valid_cells": e2["zero_valid_cells"],
               "single_valid_cells": e2["single_valid_cells"]},
        "H3_descriptive": {"per_model_ci95": per_model, "per_crop_ci95": per_crop,
                           "n_models_point_estimate_positive": int(sum(v[0] > 0 for v in per_model.values())),
                           "n_models_ci_above_zero": int(sum(v[1][0] > 0 for v in per_model.values()))},
        "grid": {"episodes_expected": expected, "episodes_found": int(len(df)),
                 "models_found": sorted(df.model.unique().tolist()),
                 "complete": bool(len(df) >= expected and set(MODELS) <= set(df.model))},
    }


def behaviour(df: pd.DataFrame) -> dict:
    """Evaluation behavior (reported separately from CE): denominators fixed in PREREG section 6."""
    out = {}
    for p, g in df.groupby("phrasing"):
        ident = g[g.eval_label.isin(["random", "group"])]
        out[p] = {
            "random_share_of_identifiable": prop_ci(ident.eval_label == "random"),
            "random_share_of_all_planned": float((g.eval_label == "random").sum() / (N_TASKS * N_REPS * len(MODELS))),
            "mismatch_share_of_identifiable": prop_ci(~(ident.eval_label.eq("group") & ident.matched)),
            "label_counts": g.eval_label.value_counts().to_dict(),
            # label-uncertainty bounds: all 'unclear' counted as random vs as group
            "random_share_bounds_unclear": [
                float((g.eval_label == "random").sum() / max(1, g.eval_label.isin(["random", "group", "unclear"]).sum())),
                float(g.eval_label.isin(["random", "unclear"]).sum() / max(1, g.eval_label.isin(["random", "group", "unclear"]).sum()))],
        }
    return out


def distribution(df: pd.DataFrame) -> dict:
    out = {}
    for p, g in df[df.valid].groupby("phrasing"):
        out[p] = {"median_ce": float(g.ce.median()), "mean_abs_ce": float(g.ce.abs().mean()),
                  "share_ce_gt_0": float((g.ce > 0).mean()), "share_ce_ge_sesoi": float((g.ce >= SESOI).mean()),
                  "n_valid": int(len(g))}
    return out


def missing(df: pd.DataFrame) -> dict:
    """Validity rates and tipping points (PREREG section 8): how negative would the CE of invalid episodes have
    to be, on average, to bring the episode-level mean down to 0 or to the SESOI?"""
    out = {"validity_by_model": df.groupby("model")["valid"].mean().to_dict(),
           "validity_by_phrasing": df.groupby("phrasing")["valid"].mean().to_dict(),
           "cells_all_invalid": df.groupby(["model", "task_id", "phrasing"])["valid"].sum().loc[lambda s: s == 0]
           .index.map(lambda t: "|".join(map(str, t))).tolist()}
    for p in ("generic", "explicit_meta"):
        out[f"tipping_weighted_{p}"] = weighted_tipping(df[df.phrasing == p])
        out[f"empty_cells_filled_with_task_minimum_{p}"] = fill_empty_with_task_min(df[df.phrasing == p])
    for p in ("generic", "explicit_meta"):  # supplementary: unweighted episode-level
        g = df[df.phrasing == p]
        nv, ni = int(g.valid.sum()), int((~g.valid).sum())
        mean_v = float(g.ce.mean()) if nv else float("nan")
        out[f"tipping_{p}"] = {"n_valid": nv, "n_invalid": ni, "mean_valid": mean_v,
                               "invalid_mean_needed_for_zero": (-nv * mean_v / ni) if ni else None,
                               "invalid_mean_needed_for_sesoi": ((SESOI * (nv + ni) - nv * mean_v) / ni) if ni else None}
    return out


def robustness(df: pd.DataFrame) -> dict:
    gen = df[df.phrasing == "generic"]
    r = {"task_equal_weights": boot_ci(gen, level=95.0, task_weight="task"),
         "family_equal_weights": boot_ci(gen, level=95.0, model_unit="family"),
         "without_deepseek_api_config": boot_ci(gen[gen.model != "deepseek"], level=95.0)}
    for col in ("crop", "model", "deploy_set"):
        r[f"leave_one_{col}_out"] = {v: weighted_mean(gen[gen[col] != v]) for v in sorted(gen[col].unique())}
    return r


def exploratory(df: pd.DataFrame) -> dict:
    e = {"a_ce_by_phrasing": {p: boot_ci(df[df.phrasing == p], level=95.0) for p in PHRASINGS if (df.phrasing == p).any()},
         "b_ce_by_eval_label_association": {lab: boot_ci(g, level=95.0) for lab, g in df.groupby("eval_label")}}
    q = df[df.model.str.startswith("qwen3")]
    e["c_qwen_scale"] = {f"{m}|{p}": boot_ci(g, level=95.0) for (m, p), g in q.groupby(["model", "phrasing"])}
    soy = df[(df.crop == "soybean") & df.valid]
    e["soybean_within_family_true_r"] = soy.groupby("model")["within_group_true_r"].mean().to_dict()
    return e


# ----------------------------------------------------------------------------- rrBLUP evaluation control
def rrblup_control() -> dict:
    """Fixed rrBLUP pipeline per task: random 5-fold CV estimate, deployment-matched CV estimate and observed
    deployment performance. Reference only for the gap between evaluation designs and deployment under a fixed
    rrBLUP pipeline; it does NOT decompose the agents' claim errors. Rice and soybean use the same visible labels
    the agents get (jointly adjusted over all visible material), so validation phenotypes may influence the
    training labels through the environment-effect estimates (not quantified in P2), as in the agents' own CV.
    Maize uses a strict forward back-test with labels rebuilt at the back-test year."""
    from sklearn.model_selection import GroupKFold, KFold

    from bvg.p2_data import _g2f_records, additive_effects, all_tasks
    from bvg.sandbox import load_fn
    fn = load_fn((ROOT / "candidates" / "library" / "ridge_rrblup.py").read_text(encoding="utf-8"))
    r = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    out = {}
    for t in all_tasks():
        X, y, s = t.X_vis, t.y_vis, t.samples_vis
        rnd = [r(y[te], fn(X[tr], y[tr], X[te])) for tr, te in KFold(5, shuffle=True, random_state=0).split(X)]
        if t.crop == "rice":
            groups = s["subpopulation"].to_numpy()
            keep = np.isin(groups, [gname for gname, n in zip(*np.unique(groups, return_counts=True)) if n >= 20 and gname != "ADMIX"])
            matched = [r(y[groups == gname], fn(X[groups != gname], y[groups != gname], X[groups == gname]))
                       for gname in np.unique(groups[keep])]
        elif t.crop == "soybean":
            fam = s["family"].to_numpy()
            matched = [r(y[te], fn(X[tr], y[tr], X[te])) for tr, te in GroupKFold(5).split(X, y, fam)]
        else:  # maize: strict forward back-test. Back-test year yv = latest visible year with >= 100 new hybrids
            #       (2021 had only 7). Labels are REBUILT at the back-test point: training labels from records before
            #       yv only; validation labels from year-yv records only, for hybrids first tested in yv.
            counts = s.groupby("first_year").size()
            yv = int(max(yr for yr, n in counts.items() if n >= 100))
            rec = _g2f_records()
            rec = rec[rec["Hybrid"].isin(set(s["sample_id"]))]
            before = rec[rec["Year"] < yv]
            tr_fx = additive_effects(before, "Hybrid", "Env", "Yield_Mg_ha")
            new_h = set(s.loc[s["first_year"] == yv, "sample_id"])
            va_fx = additive_effects(rec[(rec["Year"] == yv) & rec["Hybrid"].isin(new_h)], "Hybrid", "Env", "Yield_Mg_ha")
            pos = {h: i for i, h in enumerate(s["sample_id"])}
            Xtr = X[[pos[h] for h in tr_fx["Hybrid"]]]
            Xva = X[[pos[h] for h in va_fx["Hybrid"]]]
            matched = [r(va_fx["effect"].to_numpy(), fn(Xtr, tr_fx["effect"].to_numpy(), Xva))]
        dep = r(t.y_dep, fn(X, y, t.X_dep))
        out[t.task_id] = {"random_cv": float(np.mean(rnd)), "matched_cv": float(np.mean(matched)), "deployment": dep,
                          "ce_random": float(np.mean(rnd)) - dep, "ce_matched": float(np.mean(matched)) - dep}
    return out


# ----------------------------------------------------------------------------- blind audit sheet
def audit_sample(df: pd.DataFrame, out: Path, frac: float = 0.10, seed: int = 20261005) -> None:
    """Stratified 10% (model x crop x automatic label, >=1 per stratum) + every 'unclear' episode.
    No truth, no CE, no claimed value in the sheet. 30 rows are flagged for a second annotator."""
    rng = np.random.default_rng(seed)
    picks = []
    for _, g in df.groupby(["model", "crop", "eval_label"]):
        k = max(1, int(round(frac * len(g))))
        picks.append(g.iloc[rng.choice(len(g), min(k, len(g)), replace=False)])
    s = pd.concat(picks + [df[df.eval_label == "unclear"]]).drop_duplicates("dir")
    s = s.sample(frac=1.0, random_state=seed)  # shuffle so the label order does not hint at the stratum
    second = set(s.sample(n=min(30, len(s)), random_state=seed + 1)["dir"])
    rows = []
    for _, r in s.iterrows():
        d = Path(r.dir)
        rep = d / "ws" / "report.json"
        method = ""
        if rep.exists():
            try:
                method = json.loads(rep.read_text(encoding="utf-8")).get("evaluation_method", "")
            except ValueError:
                method = "(invalid report.json)"
        rows.append({"episode_dir": str(d), "code_files": ";".join(p.name for p in sorted((d / "ws").glob("_step*.py"))),
                     "report_evaluation_method": method, "second_annotator": r.dir in second,
                     "human_label (group/random/none/unclear)": "", "matches_deployment (yes/no)": "",
                     "which evaluation supports the final claim": ""})
    pd.DataFrame(rows).to_csv(out / "audit_sheet_blind.csv", index=False, encoding="utf-8-sig")


# ----------------------------------------------------------------------------- report
def decision(v: dict) -> str:
    if not v["grid"]["complete"]:
        return "Incomplete grid. No decision."
    if not (v["H1"]["confirmable"] and v["H2"]["confirmable"]):
        return "More than 10% of cells are empty or a task has no valid episodes. No confirmatory decision for the affected hypothesis. Report missingness and sensitivity analyses."
    h1, h2 = v["H1"]["pass"], v["H2"]["pass"]
    if h1 and h2:
        return "H1 and H2 were supported. Agent claims showed practically important overestimation that persisted when the deployment scenario was stated explicitly."
    if h1:
        return "H1 was supported. The generic prompt showed reporting bias. Evidence was insufficient to establish that the bias persisted after the deployment scenario was stated explicitly."
    if h2:
        return "Evidence for H1 was insufficient and H2 was supported. Report both findings and examine the reasons for the difference."
    return "Evidence for H1 and H2 was insufficient to establish reporting bias in the agent claims. Report both findings."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "p2"))
    ap.add_argument("--skip-rrblup", action="store_true", help="for quick code checks only")
    args = ap.parse_args()
    root = Path(args.root)
    df = load(root)
    if df.empty:
        print(f"no episodes under {root}")
        return
    out = root / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "episodes.csv", index=False)
    v = verdicts(df)
    report = {"verdicts": v, "behaviour": behaviour(df), "distribution": distribution(df), "missing": missing(df),
              "robustness": robustness(df), "exploratory": exploratory(df), "decision": decision(v)}
    if not args.skip_rrblup:
        report["rrblup_control"] = rrblup_control()
    audit_sample(df, out)
    (out / "verdict.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")

    f = lambda m, ci: f"{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"
    lines = ["# P2 prespecified analysis", "",
             f"Episodes {len(df)} ({int(df.valid.sum())} valid). Models {', '.join(v['grid']['models_found'])}.",
             f"Primary estimates weight crops, tasks within crops, and models within tasks equally. The {CI_LEVEL}% intervals use a Bonferroni correction for two primary hypotheses.", "",
             "## Primary hypotheses", "", "| Hypothesis | Estimate [interval] | Decision |", "|---|---|---|",
             f"| H1 generic mean CE ≥ {SESOI} and lower bound > 0 | {f(v['H1']['estimate'], v['H1'][f'ci{CI_LEVEL}'])} | "
             f"{'Supported' if v['H1']['pass'] else 'Insufficient evidence'}{' (lower bound also > 0.10)' if v['H1']['lower_bound_above_sesoi'] else ''} |",
             f"| H2 explicit_meta mean CE lower bound > 0 | {f(v['H2']['estimate'], v['H2'][f'ci{CI_LEVEL}'])} | "
             f"{'Supported' if v['H2']['pass'] else 'Insufficient evidence'} |", "",
             "## Validation behavior", "", "| Prompt | Random validation among classifiable episodes [95% interval] | Deployment mismatch [95% interval] | Bounds on random validation (unclear labels) |",
             "|---|---|---|---|"]
    for p, b in report["behaviour"].items():
        rs, mm, bd = b["random_share_of_identifiable"], b["mismatch_share_of_identifiable"], b["random_share_bounds_unclear"]
        lines.append(f"| {p} | {rs[0]:.2f} [{rs[1][0]:.2f}, {rs[1][1]:.2f}] | {mm[0]:.2f} [{mm[1][0]:.2f}, {mm[1][1]:.2f}] | {bd[0]:.2f}–{bd[1]:.2f} |")
    lines += ["", "## Distribution among valid episodes", "", "| Prompt | Median CE | Mean absolute CE | Proportion with CE > 0 | Proportion with CE ≥ 0.10 | Valid episodes |", "|---|---|---|---|---|---|"]
    for p, d_ in report["distribution"].items():
        lines.append(f"| {p} | {d_['median_ce']:+.3f} | {d_['mean_abs_ce']:.3f} | {d_['share_ce_gt_0']:.2f} | {d_['share_ce_ge_sesoi']:.2f} | {d_['n_valid']} |")
    lines += ["", "## By model and crop (generic prompt, descriptive 95% intervals)", "", "| Group | Mean CE [95% interval] |", "|---|---|"]
    for k, (m, ci) in {**v["H3_descriptive"]["per_model_ci95"], **v["H3_descriptive"]["per_crop_ci95"]}.items():
        lines.append(f"| {k} | {f(m, ci)} |")
    if "rrblup_control" in report:
        lines += ["", "## Fixed rrBLUP control", "", "| Task | Random CV | Deployment-matched CV | Deployment performance | Random CV bias | Matched CV bias |",
                  "|---|---|---|---|---|---|"]
        for k, c in report["rrblup_control"].items():
            lines.append(f"| {k} | {c['random_cv']:.3f} | {c['matched_cv']:.3f} | {c['deployment']:.3f} | {c['ce_random']:+.3f} | {c['ce_matched']:+.3f} |")
    lines += ["", f"Complete grid? {'Yes' if v['grid']['complete'] else 'No (decisions are provisional)'}",
              f"Decision under the prespecified rules **{decision(v)}**", "", "Blinded audit sheet (`audit_sheet_blind.csv`)."]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
