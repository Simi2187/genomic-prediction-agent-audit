"""Run P3 review and repair with a cross-family reviewer."""

from __future__ import annotations

import argparse
import json
import os
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from bvg.p2_agent import AgentConfig, ChatSession
from bvg.p2_data import all_tasks
from bvg.p2_eval import write_json
import experiments.p3_run as p3_run
from experiments.p3_run import ROOT, run_one, slug

REVIEWER_BASE_URL = "https://openrouter.ai/api/v1"
REVIEWER_MODEL = "anthropic/claude-sonnet-5.5"     # fixed in the addendum
REVIEWER_KEY_ENV = "BVG_REVIEW_KEY"
PHRASINGS = ["generic", "explicit_meta"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--agent-base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--agent-model", default="local")
    ap.add_argument("--p2-root", default=str(ROOT / "results" / "p2"))
    ap.add_argument("--concurrent", type=int, default=1)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "p3_xreview"))
    args = ap.parse_args()

    for env in (REVIEWER_KEY_ENV,) + (("BVG_API_KEY",) if "127.0.0.1" not in args.agent_base_url else ()):
        if not os.environ.get(env):
            raise SystemExit(f"environment variable {env} is not set")
    agent_cfg = AgentConfig(base_url=args.agent_base_url, model=args.agent_model)
    if "127.0.0.1" in args.agent_base_url:            # same role-alternation handling as P3 (v0.4.1)
        p3_run.STRICT_ALTERNATION = p3_run.probe_strict_alternation(args.agent_base_url)
        print(f"local chat template requires strict role alternation: {p3_run.STRICT_ALTERNATION}", flush=True)
    reviewer_cfg = AgentConfig(base_url=REVIEWER_BASE_URL, model=REVIEWER_MODEL, temperature=0.0,
                               api_key_env=REVIEWER_KEY_ENV)

    out_model = Path(args.out_root) / slug(args.model_name)
    out_model.mkdir(parents=True, exist_ok=True)
    # Probe once and record which model actually answered (reproducibility of a closed model).
    probe = ChatSession(reviewer_cfg).complete([{"role": "user", "content": "Reply with the single word OK."}])
    (out_model / f"config-{datetime.now():%Y%m%d-%H%M%S}.json").write_text(json.dumps({
        "started": datetime.now().astimezone().isoformat(timespec="seconds"), "args": vars(args),
        "reviewer": {"base_url": REVIEWER_BASE_URL, "model": REVIEWER_MODEL, "temperature": 0.0,
                     "model_reported_by_api": probe["model_reported"]}}, indent=2), encoding="utf-8")
    print(f"reviewer answered as: {probe['model_reported']}", flush=True)

    p2_model = Path(args.p2_root) / slug(args.model_name)
    jobs = []
    for t in all_tasks():
        for ph in PHRASINGS:
            for p2_dir in sorted((p2_model / slug(t.task_id) / ph).glob("rep*")):
                od = out_model / slug(t.task_id) / ph / p2_dir.name / "llm"
                if (p2_dir / "result.json").exists() and not (od / "result.json").exists():
                    jobs.append((t, p2_dir, od))
    print(f"{len(jobs)} cross-review runs to do for {args.model_name}", flush=True)

    def run(job):
        t, p2_dir, od = job
        od.mkdir(parents=True, exist_ok=True)
        try:
            res = run_one(t, p2_dir, od, "llm", agent_cfg, reviewer_cfg) | {"reviewer_model": REVIEWER_MODEL}
            write_json(od / "result.json", res)
            msg = (f"status={res['status']} rounds={res['n_rounds']} p2_ce={res['p2_ce']} "
                   f"system_ce={res['system_ce']}")
        except Exception:
            (od / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            msg = "ERROR (see error.txt)"
        print(f"{datetime.now():%H:%M:%S} {t.task_id} | {p2_dir.parent.name} | {p2_dir.name}: {msg}", flush=True)

    with ThreadPoolExecutor(args.concurrent) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
