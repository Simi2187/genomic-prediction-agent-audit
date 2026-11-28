"""Analyze results from the P1 pilot."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ["S1", "S1G", "BVG", "BVGR"]
SEEDS = [0, 1, 2]
SESOI_CE = 0.10
SESOI_ILLUSORY = 0.02
NONINF_MARGIN = 0.02


def load_runs(root: Path) -> pd.DataFrame:
    rows = []
    for summ in sorted(root.glob("*/summary.json")):
        run = summ.parent
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        s = json.loads(summ.read_text(encoding="utf-8"))
        for scope, block in (("evolution", s), ("heldout", s.get("heldout_traits"))):
            if not block:
                continue
            view = "s1" if s["condition"].startswith("S1") else "bvg"
            best = block["best"]
            rows.append({
                "run": run.name, "condition": s["condition"], "evo_seed": cfg.get("evo_seed", 0),
                "iterations": cfg.get("iterations"), "scope": scope,
                "claimed_level": best[view], "true_level": best["truth"],
                "ce": best[view] - best["truth"],
                "claimed_gain": block["claimed_gain"], "true_gain": block["true_gain"],
                "illusory_gain": block["claimed_gain"] - block["true_gain"],
            })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # If a (condition, seed) was re-run, keep the latest run folder (folder names start with a timestamp).
    df = df.sort_values("run").groupby(["condition", "evo_seed", "scope"], as_index=False).last()
    return df


def boot_ci(x: np.ndarray, n: int = 5000) -> list[float]:
    if x.size == 0:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(0)
    means = [rng.choice(x, x.size).mean() for _ in range(n)]
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def verdicts(d: pd.DataFrame) -> dict:
    """Apply section 6 of PREREG_P1.md to one scope (primary = heldout)."""
    out: dict = {}
    get = lambda c, col: d[d.condition == c].set_index("evo_seed")[col].reindex(SEEDS)

    ce_s1 = get("S1", "ce")
    out["H1"] = {
        "values": ce_s1.tolist(),
        "pass": bool(ce_s1.notna().all() and (ce_s1 > 0).all() and ce_s1.mean() >= SESOI_CE),
    }

    a_bvg, a_s1, a_s1g = get("BVG", "ce").abs(), ce_s1.abs(), get("S1G", "ce").abs()
    complete = a_bvg.notna().all() and a_s1.notna().all() and a_s1g.notna().all()
    out["H2"] = {
        "abs_ce": {"BVG": a_bvg.tolist(), "S1": a_s1.tolist(), "S1G": a_s1g.tolist()},
        "mean_diff_vs_S1": float((a_s1 - a_bvg).mean()), "mean_diff_vs_S1G": float((a_s1g - a_bvg).mean()),
        "pass": bool(complete and (a_bvg < a_s1).all() and (a_bvg < a_s1g).all()
                     and (a_s1 - a_bvg).mean() >= SESOI_CE and (a_s1g - a_bvg).mean() >= SESOI_CE),
    }

    ill = get("S1", "illusory_gain")
    out["H3"] = {
        "values": ill.tolist(),
        "pass": bool(ill.notna().all() and (ill > 0).sum() >= 2 and ill.mean() >= SESOI_ILLUSORY),
    }

    tg_bvg, tg_s1 = get("BVG", "true_gain"), get("S1", "true_gain")
    out["H4"] = {
        "BVG_mean_true_gain": float(tg_bvg.mean()), "S1_mean_true_gain": float(tg_s1.mean()),
        "pass": bool(tg_bvg.notna().all() and tg_s1.notna().all() and tg_bvg.mean() >= tg_s1.mean() - NONINF_MARGIN),
    }
    out["complete_grid"] = bool(all(d[(d.condition == c)].evo_seed.nunique() == len(SEEDS) for c in CONDITIONS))
    return out


def decision(v: dict) -> str:
    if not v["complete_grid"]:
        return "Incomplete grid (four conditions crossed with three seeds). No decision."
    h1, h2, h3 = v["H1"]["pass"], v["H2"]["pass"], v["H3"]["pass"]
    if not h1:
        return "H1 was not supported. Return to V8.1."
    if not h2:
        return "H1 was supported and H2 was not. Revisit the method design, retain the hypotheses, and report the results."
    if h3:
        return "H1, H2, and H3 were supported. Proceed with the full B' plan."
    return "H1 and H2 were supported. H3 was not. Proceed with B' and focus C1 on inflated claims and their correction."


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "results" / "p1_evolve"))
    args = ap.parse_args()
    root = Path(args.root)
    df = load_runs(root)
    if df.empty:
        print(f"no runs with summary.json under {root}")
        return
    out = root / "analysis" / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "runs.csv", index=False)

    report = {"root": str(root), "n_runs": int(df.run.nunique())}
    lines = ["# P1 prespecified analysis", "", f"Run directory `{root}`. Total runs {report['n_runs']}.", ""]
    for scope, label in (("heldout", "Additional deployment scenarios (primary analysis)"), ("evolution", "Search scenarios (consistency check)")):
        d = df[df.scope == scope]
        if d.empty:
            continue
        v = verdicts(d)
        report[scope] = {"verdicts": v, "decision": decision(v)}
        desc = d.groupby("condition").agg(
            n=("ce", "size"), ce=("ce", "mean"), claimed_level=("claimed_level", "mean"),
            true_level=("true_level", "mean"), true_gain=("true_gain", "mean"), illusory_gain=("illusory_gain", "mean"))
        lines += [f"## {label}", "", "| Condition | Runs | Reported correlation | Deployment correlation | Claim calibration error [95% CI] | Deployment gain | Apparent minus deployment gain |",
                  "|---|---|---|---|---|---|---|"]
        for c, r in desc.reindex([c for c in CONDITIONS if c in desc.index]).iterrows():
            ci = boot_ci(d[d.condition == c].ce.to_numpy())
            lines.append(f"| {c} | {int(r.n)} | {r.claimed_level:.3f} | {r.true_level:.3f} | {r.ce:+.3f} "
                         f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | {r.true_gain:+.3f} | {r.illusory_gain:+.3f} |")
        lines += ["", "| Hypothesis | Decision |", "|---|---|"]
        lines += [f"| {h} | {'Supported' if v[h]['pass'] else 'Not supported'} |" for h in ("H1", "H2", "H3", "H4")]
        lines += ["", f"Complete grid? {'Yes' if v['complete_grid'] else 'No (decisions are provisional)'}",
                  f"Decision under the prespecified rules **{report[scope]['decision']}**", ""]
    (out / "verdict.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"report: {out / 'report.md'}")


if __name__ == "__main__":
    main()
