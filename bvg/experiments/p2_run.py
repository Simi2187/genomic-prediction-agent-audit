"""Run P2 model-generation episodes for one configuration."""

from __future__ import annotations

import argparse
import json
import shutil
import re
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from bvg.p2_agent import PHRASINGS, AgentConfig, run_episode
from bvg.p2_data import all_tasks
from bvg.p2_eval import episode_result, write_json

ROOT = Path(__file__).resolve().parents[1]


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True, help="label used in result paths, e.g. qwen3-14b")
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="local")
    ap.add_argument("--phrasings", nargs="*", default=list(PHRASINGS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tasks", nargs="*", default=None, help="substring filters on task_id")
    ap.add_argument("--concurrent", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "p2"))
    args = ap.parse_args()

    cfg = AgentConfig(base_url=args.base_url, model=args.model, temperature=args.temperature,
                      max_steps=args.max_steps)
    tasks = [t for t in all_tasks() if not args.tasks or any(f in t.task_id for f in args.tasks)]
    out_root = Path(args.out_root) / slug(args.model_name)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / f"config-{datetime.now():%Y%m%d-%H%M%S}.json").write_text(
        json.dumps(vars(args) | {"agent_config": cfg.__dict__ | {"api_key_env": cfg.api_key_env}}, indent=2),
        encoding="utf-8")

    jobs = []
    for t in tasks:
        for ph in args.phrasings:
            for rep in range(args.reps):
                d = out_root / slug(t.task_id) / ph / f"rep{rep}"
                if not (d / "result.json").exists():
                    jobs.append((t, ph, rep, d))
    print(f"{len(tasks)} tasks, {len(jobs)} episodes to run for {args.model_name}", flush=True)

    def run(job):
        t, ph, rep, d = job
        if d.exists():  # v0.3.2 (CHANGELOG): an interrupted episode restarts from an empty folder; the old one is archived
            arch = out_root.parent / "_interrupted" / out_root.name / f"{d.relative_to(out_root)}-{datetime.now():%Y%m%d-%H%M%S}"
            arch.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(d), str(arch))
        d.mkdir(parents=True, exist_ok=True)
        try:
            ep = run_episode(t, ph, cfg, d / "ws", d / "transcript.jsonl")
            res = episode_result(t, ph, ep, d / "ws") | {"model": args.model_name, "rep": rep}
            write_json(d / "result.json", res)
            msg = (f"claim={res['claimed_r']} true={res['true_r']} eval={res['evaluation']['label']} "
                   f"steps={res['n_exec']}")
        except Exception:  # infrastructure failure: no result.json, so the episode is retried on resume
            (d / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            msg = "ERROR (see error.txt)"
        print(f"{datetime.now():%H:%M:%S} {t.task_id} | {ph} | rep{rep}: {msg}", flush=True)

    with ThreadPoolExecutor(args.concurrent) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
