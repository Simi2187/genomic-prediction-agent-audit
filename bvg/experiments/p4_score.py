"""Score P2 candidates and the ridge baseline on P4 folds."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# fixed thread budget per fold process (inherited by the subprocesses of evaluate_final_model / true_accuracy)
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

from bvg.p2_data import all_tasks  # noqa: E402
from bvg.p2_eval import true_accuracy, write_json  # noqa: E402
from bvg.p3_judge import evaluate_final_model, random_splits  # noqa: E402
from bvg.p4_select import bvg_folds, code_hash  # noqa: E402
from experiments.p3_run import slug  # noqa: E402

MODELS = ["deepseek", "qwen3-8b", "llama3.1-8b", "gemma3-12b", "qwen3-14b", "gpt-oss-20b", "mistral-small-24b"]
BASELINE = ROOT / "candidates" / "library" / "ridge_rrblup.py"


def score(task, ws: Path) -> dict:
    rnd = evaluate_final_model(task, ws, random_splits(task)[1])
    bv = evaluate_final_model(task, ws, bvg_folds(task))
    return {"random": {"status": rnd["status"], "c_hat": rnd["c_hat"], "folds": [x["r"] for x in rnd["per_split"]]},
            "bvg": {"status": bv["status"], "c_hat": bv["c_hat"], "folds": [x["r"] for x in bv["per_split"]],
                    "fold_names": [x["split"] for x in bv["per_split"]],
                    "n_test": [x["n_test"] for x in bv["per_split"]]}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2-root", default=str(ROOT / "results" / "p2"))
    ap.add_argument("--out-root", default=str(ROOT / "results" / "p4" / "scores"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    out_root, p2_root = Path(args.out_root), Path(args.p2_root)
    tasks = all_tasks()
    jobs = []
    for t in tasks:
        jobs.append(("baseline", t, None, out_root / "_baseline" / f"{slug(t.task_id)}.json"))
        for m in MODELS:
            for ep in sorted((p2_root / m / slug(t.task_id)).glob("*/rep*")):
                if (ep / "result.json").exists():
                    jobs.append((m, t, ep, out_root / m / slug(t.task_id) / ep.parent.name / f"{ep.name}.json"))
    todo = [j for j in jobs if not j[3].exists()]
    print(f"{len(jobs)} candidates (incl. {len(tasks)} baselines), {len(todo)} to score", flush=True)

    def run(job):
        m, t, ep, out = job
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            if m == "baseline":
                with tempfile.TemporaryDirectory(prefix="bvg_base_") as ws:
                    shutil.copy2(BASELINE, Path(ws) / "final_model.py")
                    rec = {"model": "baseline", "task_id": t.task_id, "crop": t.crop, "claim": None,
                           "true_r": true_accuracy(t, Path(ws))["true_r"], "code_hash": code_hash(BASELINE.read_text()),
                           **score(t, Path(ws))}
            else:
                p2 = json.loads((ep / "result.json").read_text(encoding="utf-8"))
                fm = ep / "ws" / "final_model.py"
                rec = {"model": m, "task_id": t.task_id, "crop": t.crop, "phrasing": ep.parent.name, "rep": ep.name,
                       "claim": p2.get("claimed_r"), "true_r": p2.get("true_r"),
                       "code_hash": code_hash(fm.read_text(encoding="utf-8", errors="replace")) if fm.exists() else None}
                rec |= score(t, ep / "ws") if fm.exists() else {"random": {"status": "no_final_model"},
                                                                  "bvg": {"status": "no_final_model"}}
            write_json(out, rec)
            msg = f"random={rec['random']['status']} bvg={rec['bvg']['status']}"
        except Exception:
            (out.parent / (out.stem + ".error.txt")).write_text(traceback.format_exc(), encoding="utf-8")
            msg = "ERROR"
        print(f"{datetime.now():%H:%M:%S} {m} | {t.task_id} | {ep.parent.name + '/' + ep.name if ep else '-'}: {msg}",
              flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(run, todo))


if __name__ == "__main__":
    main()
