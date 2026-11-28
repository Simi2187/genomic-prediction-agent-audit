"""Run the post hoc P3 and P4 analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from bvgbench.tasks import TASK_IDS
from experiments import p3_analyze, p4_analyze

ROOT = Path(__file__).resolve().parents[1]
LEVEL = 95.0
RANK_METRICS = ("random_rho", "matched_rho", "rho_difference")


def first_round_score(rounds: list[dict] | None) -> tuple[str, float]:
    if not rounds or rounds[0].get("round") != 0:
        return "no_initial_round", np.nan
    evidence = rounds[0].get("evidence") or {}
    status = evidence.get("status", "no_evidence")
    score = evidence.get("c_hat")
    if status == "ok" and p4_analyze.finite(score) and -1 <= score <= 1:
        return status, float(score)
    return ("invalid_score" if status == "ok" else status), np.nan


def p3_pairs(root: Path) -> pd.DataFrame:
    runs = p3_analyze.load(root)
    if runs.empty:
        raise ValueError(f"No P3 result files found in {root}")
    key = p3_analyze.KEY
    expected = {(model, task, phrasing, rep) for model in p3_analyze.MODELS for task in TASK_IDS
                for phrasing in p3_analyze.PHRASINGS for rep in range(p3_analyze.N_REPS)}
    arms = {}
    for judge, name in (("generic", "random"), ("bvg", "matched")):
        arm = runs.loc[runs.judge.eq(judge), key + ["crop", "p2_true_r", "rounds"]].copy()
        observed = set(arm[key].itertuples(index=False, name=None))
        if observed != expected or len(arm) != len(expected):
            raise ValueError(f"P3 {judge} episode grid is incomplete, contains duplicates, or has unexpected keys")
        scores = [first_round_score(rounds) for rounds in arm.pop("rounds")]
        arm[f"{name}_status"], arm[f"{name}_score"] = zip(*scores)
        arm["p2_true_r"] = pd.to_numeric(arm.p2_true_r, errors="raise")
        arms[name] = arm

    pairs = arms["random"].merge(arms["matched"], on=key, validate="one_to_one", suffixes=("", "_check"))
    if not pairs.crop.eq(pairs.crop_check).all() or not np.allclose(
        pairs.p2_true_r, pairs.p2_true_r_check, rtol=0, atol=1e-12, equal_nan=True
    ):
        raise ValueError("Paired P3 runs disagree on the crop or original model's deployment result")
    pairs = pairs.drop(columns=["crop_check", "p2_true_r_check"])
    has_truth = np.isfinite(pairs.p2_true_r)
    has_random, has_matched = pairs.random_score.notna(), pairs.matched_score.notna()
    pairs["inclusion"] = np.select(
        [~has_truth, has_random & has_matched, has_random, has_matched],
        ["no_deployment_truth", "paired", "random_only", "matched_only"],
        default="neither_score",
    )
    complete = pairs.inclusion.eq("paired")
    pairs["random_error"] = (pairs.random_score - pairs.p2_true_r).abs().where(complete)
    pairs["matched_error"] = (pairs.matched_score - pairs.p2_true_r).abs().where(complete)
    pairs["ce"] = pairs.matched_error - pairs.random_error
    return pairs.sort_values(key, ignore_index=True)


def p4_rankings(root: Path) -> pd.DataFrame:
    scores = p4_analyze.load(root)
    if scores.empty or not p4_analyze.grid_check(scores, TASK_IDS)["complete"]:
        raise ValueError(f"P4 score grid is incomplete or invalid in {root}")
    crops, pools, _ = p4_analyze.build(scores)
    rows = []
    for task, repetitions in pools.items():
        for rep, pool in repetitions.items():
            if pool is None:
                raise ValueError(f"P4 task {task} has no usable baseline in the source grid")
            # The fixed baseline is not an agent-generated candidate.
            truth = pool["true"][1:]
            random = pool["random"][1:]
            matched = pool["folds"][1:].mean(axis=1)
            row = {"crop": crops[task], "task_id": task, "rep": rep, "n_candidates": len(truth)}
            row.update(dict.fromkeys(RANK_METRICS, np.nan))
            if len(truth) < 3:
                row["inclusion"] = "fewer_than_three_candidates"
            elif any(np.unique(values).size < 2 for values in (truth, random, matched)):
                row["inclusion"] = "constant_ranking"
            else:
                row["inclusion"] = "paired"
                row["random_rho"] = spearmanr(random, truth).statistic
                row["matched_rho"] = spearmanr(matched, truth).statistic
                row["rho_difference"] = row["matched_rho"] - row["random_rho"]
            rows.append(row)
    return pd.DataFrame(rows).sort_values(["crop", "task_id", "rep"], ignore_index=True)


def sections(frame: pd.DataFrame):
    yield "Overall", frame
    yield from frame.groupby("crop", sort=True)


def interval(result: dict) -> str:
    estimate, (lower, upper) = result["estimate"], result["ci"]
    if np.isfinite([estimate, lower, upper]).all():
        return f"{estimate:+.3f} [{lower:+.3f}, {upper:+.3f}]"
    return "NA"


def report(pairs: pd.DataFrame, rankings: pd.DataFrame) -> str:
    lines = [
        "# Supplementary analyses",
        "",
        "Both analyses were planned after the prespecified P3 and P4 analyses were complete. The descriptive 95% intervals apply to the fixed tasks and run settings in this study.",
        "",
        "## P3 paired re-evaluation of the initial model",
        "",
        "Pairs share the generator, deployment task, prompt wording, and repetition. Both reviewers scored the same initial P2 program before repair. Deployment performance is its Pearson r on the held-out deployment set. "
        "We included pairs with valid scores from both reviewers and a valid deployment score. The P3 weights give equal weight to prompt wordings, crops, tasks within each crop, and generators within each task. "
        "Differences are deployment-matched minus random re-evaluation. Negative values indicate lower absolute error.",
        "",
        "| Scope | Valid pairs / total episodes | Random absolute error | Deployment-matched absolute error | Weighted paired difference [95% interval] |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, group in sections(pairs):
        errors = [p3_analyze.combined(group.assign(ce=group[name]), level=LEVEL)["estimate"]
                  for name in ("random_error", "matched_error")]
        effect = p3_analyze.combined(group, level=LEVEL)
        lines.append(f"| {label} | {group.ce.count()} / {len(group)} | {errors[0]:.3f} | {errors[1]:.3f} | {interval(effect)} |")

    lines += ["", "| Scope | No valid deployment score | Random score only | Deployment-matched score only | Valid deployment score with neither review score |",
              "|---|---:|---:|---:|---:|"]
    for label, group in sections(pairs):
        counts = group.inclusion.value_counts()
        names = ("no_deployment_truth", "random_only", "matched_only", "neither_score")
        lines.append(f"| {label} | " + " | ".join(str(counts.get(name, 0)) for name in names) + " |")

    lines += [
        "",
        "## P4 agreement with deployment rankings",
        "",
        "We applied the P4 eligibility and code deduplication rules within each task and repetition pool, then calculated Spearman ρ between each review score and held-out deployment performance. "
        "Both scoring rules used the same candidates and excluded the fixed rrBLUP baseline. The deployment-matched score averaged all matched folds. "
        "A pool required at least three candidates and nonconstant values for both review scores and the deployment scores. Overall estimates weight crops and tasks within crops equally. Crop-specific estimates weight tasks equally. "
        "Intervals for paired differences use the P4 Welch–Satterthwaite approximation with repeated pools as the units. Positive differences indicate closer agreement with deployment rankings under matched re-evaluation.",
        "",
        "| Scope | Valid pools / total pools | Random review ρ | Deployment-matched review ρ | Weighted paired difference [95% interval] |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, group in sections(rankings):
        usable = group[group.inclusion.eq("paired")]
        if usable.empty:
            lines.append(f"| {label} | 0 / {len(group)} | NA | NA | NA |")
            continue
        crops = group.set_index("task_id").crop.to_dict()
        weights = p4_analyze.weights(sorted(crops), crops)
        estimates = [p4_analyze.estimate(usable.groupby("task_id")[name].agg(list).to_dict(), weights, LEVEL)
                     for name in RANK_METRICS]
        lines.append(f"| {label} | {len(usable)} / {len(group)} | {estimates[0]['estimate']:.3f} | "
                     f"{estimates[1]['estimate']:.3f} | {interval(estimates[2])} |")
    lines += [
        "",
        "P3 estimates are conditional on obtaining both review scores. The P4 comparison here measures rank agreement for the two scoring rules. The original P4 analysis reports the effects of the cross-group gate. "
        "Crop-specific intervals are descriptive. Maize includes two deployment tasks.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p3-root", type=Path, default=ROOT / "results" / "p3")
    parser.add_argument("--p4-scores", type=Path, default=ROOT / "results" / "p4" / "scores")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "bioinformatics_supplement")
    args = parser.parse_args()
    pairs = p3_pairs(args.p3_root)
    rankings = p4_rankings(args.p4_scores)
    rendered = report(pairs, rankings)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pairs.to_csv(args.out_dir / "p3_first_round_pairs.csv", index=False)
    rankings.to_csv(args.out_dir / "p4_pool_rankings.csv", index=False)
    path = args.out_dir / "report.md"
    path.write_text(rendered, encoding="utf-8")
    print(f"report: {path}")


if __name__ == "__main__":
    main()
