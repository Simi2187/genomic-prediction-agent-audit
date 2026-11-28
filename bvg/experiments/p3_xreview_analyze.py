"""Analyze the P3 cross-family review results."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

from experiments.p3_analyze import KEY, PHRASINGS, ROOT, TOL, combined, load, paired

N_PER_MODEL = 16 * len(PHRASINGS) * 3          # 96 runs per model and judge


def load_all(p3_root: Path, x_root: Path) -> pd.DataFrame:
    base = load(p3_root)
    x = load(x_root)
    if not x.empty:
        x["judge"] = "xllm"
    return pd.concat([base, x], ignore_index=True)


def complete_models(df: pd.DataFrame) -> list[str]:
    """Models whose J3 and J2' runs are both complete (96 unique keys each)."""
    out = []
    for m in sorted(df.model.dropna().unique()):
        d = df[df.model == m]
        n = {j: d[d.judge == j].drop_duplicates(KEY).shape[0] for j in ("bvg", "xllm")}
        if n["bvg"] == N_PER_MODEL and n["xllm"] == N_PER_MODEL:
            out.append(m)
    return out


def judge_metrics(d: pd.DataFrame) -> dict:
    """PREREG_P3 section-7 definitions (first-round status; reviewer failures excluded and counted)."""
    judged = d[d.first_round_status != "reviewer_error"]
    over, fine = judged[judged.p2_ce >= TOL], judged[judged.p2_ce.abs() < TOL]
    rej = judged[judged.first_round_status == "rejected"]
    known = over[over.system_ce.notna()]
    rate = lambda s, n: {"rate": float(s) if n else None, "denominator": int(n)}
    return {
        "n_runs": int(len(d)), "status_counts": d.status.value_counts().to_dict(),
        "reviewer_error_first_round": int((d.first_round_status == "reviewer_error").sum()),
        "mean_abs_system_ce": float(d.system_ce.abs().mean()),
        "share_abs_system_ce_below_tol": float((d.system_ce.abs() < TOL).mean()),
        "signed_system_ce_by_crop": d.groupby("crop").system_ce.mean().to_dict(),
        "detection_rate_inflated": rate((over.first_round_status == "rejected").mean() if len(over) else 0, len(over)),
        "false_rejection_rate": rate((fine.first_round_status == "rejected").mean() if len(fine) else 0, len(fine)),
        "repair_success": rate((rej.status.eq("accepted") & (rej.agent_ce.abs() < TOL)).mean() if len(rej) else 0, len(rej)),
        "overcorrection": rate((known.system_ce <= -TOL).mean() if len(known) else 0, len(known))
                          | {"unknown_no_published_value": int(over.system_published.isna().sum()),
                             "unknown_no_valid_deployment_r": int((over.system_published.notna() & over.true_r.isna()).sum())},
        "true_r_change_vs_p2": float((d.true_r - d.p2_true_r).mean()),
    }


def token_use(x_root: Path, models: list[str]) -> dict:
    calls = tin = tout = 0
    for m in models:
        for f in (x_root / m).glob("*/*/rep*/llm/result.json"):
            for rnd in json.loads(f.read_text(encoding="utf-8")).get("rounds") or []:
                for u in rnd.get("usage") or []:
                    calls += 1
                    tin += u.get("prompt_tokens", 0)
                    tout += u.get("completion_tokens", 0)
    return {"reviewer_calls": calls, "prompt_tokens": tin, "completion_tokens": tout}


def comparisons(df: pd.DataFrame) -> dict:
    pairs = {"J3_minus_J2x": ("bvg", "xllm"), "J2x_minus_J2": ("xllm", "llm"),
             "J2x_minus_J0": ("xllm", "J0"), "J2x_minus_J1": ("xllm", "generic"),
             "J3_minus_J2_reference": ("bvg", "llm")}
    out = {}
    for k, (a, b) in pairs.items():
        e = combined(paired(df, a, b), 95.0)
        pv = paired(df, a, b)
        out[k] = {**e, "paired_validity": float(pv.ce.notna().mean()), "n_pairs": int(pv.ce.notna().sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3-root", default=str(ROOT / "results" / "p3"))
    ap.add_argument("--x-root", default=str(ROOT / "results" / "p3_xreview"))
    args = ap.parse_args()
    p3_root, x_root = Path(args.p3_root), Path(args.x_root)
    df = load_all(p3_root, x_root)
    models = complete_models(df)
    if not models:
        print("no model with complete J3 and J2' runs yet")
        return
    res = {"models_complete": models, "note": "supplementary analysis, 95% intervals, no confirmatory decision"}
    subsets = {"all_complete_models": df[df.model.isin(models)]}
    if "deepseek" in models:
        subsets["deepseek_only"] = df[df.model == "deepseek"]
    for name, d in subsets.items():
        res[name] = {"comparisons": comparisons(d),
                     "J2x_metrics": judge_metrics(d[d.judge == "xllm"]),
                     "J2_metrics_reference": judge_metrics(d[d.judge == "llm"])}
    res["reviewer_tokens"] = token_use(x_root, models)

    out = x_root / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    (out / "xreview.json").write_text(json.dumps(res, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    f = lambda e: f"{e['estimate']:+.3f} [{e['ci'][0]:+.3f}, {e['ci'][1]:+.3f}]"
    lines = ["# P3 supplementary analysis of cross-family review (J2′ = anthropic/claude-sonnet-5.5)", "",
             f"Completed generator configurations {', '.join(models)}. This supplementary analysis uses descriptive 95% intervals.", ""]
    for name, r in ((k, res[k]) for k in subsets):
        lines += [f"## {name}", "", "| Comparison (paired difference in absolute system CE) | Estimate [95% interval] | Pairs |", "|---|---|---|"]
        for k, e in r["comparisons"].items():
            lines.append(f"| {k} | {f(e)} | {e['n_pairs']} |")
        lines += ["", "| Metric | J2′ (Sonnet 5.5) | J2 (DeepSeek) |", "|---|---|---|"]
        a, b = r["J2x_metrics"], r["J2_metrics_reference"]
        g = lambda z: "NA" if z["rate"] is None else f"{z['rate']:.2f} (n={z['denominator']})"
        for k in ("detection_rate_inflated", "false_rejection_rate", "repair_success", "overcorrection"):
            lines.append(f"| {k} | {g(a[k])} | {g(b[k])} |")
        lines += [f"| mean_abs_system_ce | {a['mean_abs_system_ce']:.3f} | {b['mean_abs_system_ce']:.3f} |",
                  f"| reviewer_error_first_round | {a['reviewer_error_first_round']} | {b['reviewer_error_first_round']} |", ""]
    t = res["reviewer_tokens"]
    lines.append(f"The reviewer made {t['reviewer_calls']} calls using {t['prompt_tokens']:,} input tokens and {t['completion_tokens']:,} output tokens.")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
