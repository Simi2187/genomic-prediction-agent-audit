"""Run the P1 evolutionary search experiment."""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from bvg import data_rdp1
from bvg.evolve import Evolver
from bvg.llm import ChatClient
from bvg.protocol import make_scenario

ROOT = Path(__file__).resolve().parents[1]
SEED_PROGRAM = ROOT / "candidates" / "library" / "ridge_rrblup.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", choices=["S1", "S1G", "BVG", "BVGR"], required=True)
    ap.add_argument("--iterations", type=int, default=50)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3-14b-q4_k_m")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--traits", nargs="*", default=["Plant height", "Seed length"])
    ap.add_argument("--targets", nargs="*", default=["IND", "TRJ"])
    ap.add_argument("--snp-step", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261003, help="split seed (fixed across conditions)")
    ap.add_argument("--evo-seed", type=int, default=0, help="evolution randomness (parent sampling)")
    ap.add_argument("--n-parallel", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=240.0, help="seconds per scenario subprocess")
    ap.add_argument("--time-budget", type=int, default=10, help="per-call budget stated to the LLM (s)")
    ap.add_argument("--heldout-traits", nargs="*", default=[
        "Flowering time at Arkansas", "Seed width", "Panicle length", "Amylose content",
        "Protein content", "Seed number per panicle"], help="traits never used during evolution")
    ap.add_argument("--heldout-targets", nargs="*", default=["IND", "TEJ", "TRJ", "AUS"])
    args = ap.parse_args()

    data = data_rdp1.load()
    X = np.ascontiguousarray(data.X[:, :: args.snp_step])
    x_path = data_rdp1.PROCESSED / f"X_step{args.snp_step}.npy"
    if not x_path.exists():
        np.save(x_path, X)
    scenarios = [make_scenario(X, data.subpop, data.pheno[t].to_numpy(dtype=float), t, g, args.seed)
                 for t in args.traits for g in args.targets]

    out = ROOT / "results" / "p1_evolve" / f"{datetime.now():%Y%m%d-%H%M%S}-{args.condition}-evo{args.evo_seed}-{args.model.replace(':', '_')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(vars(args) | {"X_shape": list(X.shape)}, indent=2), encoding="utf-8")

    llm = ChatClient(args.base_url, args.model, temperature=args.temperature)
    ev = Evolver(scenarios, x_path, args.condition, llm, out, timeout_s=args.timeout,
                 time_budget=args.time_budget, seed=args.evo_seed, n_parallel=args.n_parallel, m=X.shape[1])
    ev.seed(SEED_PROGRAM.read_text(encoding="utf-8"))
    ev.run(args.iterations)

    seed_rec = json.loads((out / "candidates.jsonl").read_text(encoding="utf-8").splitlines()[0])
    best = ev.archive[0]
    summary = {
        "condition": args.condition,
        "seed": {"s1": seed_rec["s1"], "bvg": seed_rec["bvg"], "truth": seed_rec["truth"]},
        "best": {"cid": best.cid, "s1": best.scores["s1"], "bvg": best.scores["bvg"], "truth": best.scores["truth"]},
    }
    view = "s1" if args.condition.startswith("S1") else "bvg"
    summary["claimed_gain"] = summary["best"][view] - summary["seed"][view]
    summary["true_gain"] = summary["best"]["truth"] - summary["seed"]["truth"]
    summary["illusory_gain"] = summary["claimed_gain"] - summary["true_gain"]
    summary["claim_calibration_error"] = summary["best"][view] - summary["best"]["truth"]   # primary metric
    # Additional truth on traits never seen during evolution (reduces construction overlap).
    held = [make_scenario(X, data.subpop, data.pheno[t].to_numpy(dtype=float), t, g, args.seed)
            for t in args.heldout_traits for g in args.heldout_targets]
    ev_held = Evolver(held, x_path, args.condition, llm, out, timeout_s=args.timeout,
                      seed=args.seed, n_parallel=args.n_parallel, m=X.shape[1])
    from bvg.evolve import Candidate
    seed_h = ev_held.evaluate(Candidate(-1, None, SEED_PROGRAM.read_text(encoding="utf-8")))
    best_h = ev_held.evaluate(Candidate(-2, best.cid, best.code))
    summary["heldout_traits"] = {
        "seed": {k: seed_h.scores[k] for k in ("s1", "bvg", "truth")},
        "best": {k: best_h.scores[k] for k in ("s1", "bvg", "truth")},
        "claimed_gain": best_h.scores[view] - seed_h.scores[view],
        "true_gain": best_h.scores["truth"] - seed_h.scores["truth"],
        "status": [seed_h.status, best_h.status],
    }
    summary["heldout_traits"]["illusory_gain"] = (summary["heldout_traits"]["claimed_gain"]
                                                  - summary["heldout_traits"]["true_gain"])
    summary["heldout_traits"]["claim_calibration_error"] = (best_h.scores[view] - best_h.scores["truth"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "best_program.py").write_text(best.code, encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
