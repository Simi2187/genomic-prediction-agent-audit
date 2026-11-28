"""Run P3 review and repair on completed P2 episodes."""

from __future__ import annotations

import argparse
import json
import re
import shutil
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

from bvg.p2_agent import POLICY, AgentConfig, ChatSession, deliverable_problem, extract_code, run_code
from bvg.p2_data import all_tasks
from bvg.p2_eval import true_accuracy, write_json
from bvg.p3_judge import judge_llm, judge_reeval, valid_claim

ROOT = Path(__file__).resolve().parents[1]
MAX_REPAIRS = 2
EXTRA_EXEC = 6
MAX_POLICY_BLOCKS = 5          # exit rules for one repair round (pre-registered)
MAX_REPLIES_PER_REPAIR = 3 * EXTRA_EXEC
# v0.4.1 (class B, CHANGELOG): some local chat templates (Mistral-Small-3.2, Gemma-3) reject two consecutive messages
# with the same role, which arise when a P2 conversation ended on a user turn and the witness is appended as a user
# turn. For such servers (detected once by a probe) consecutive same-role messages are merged before sending.
# Servers that accept the plain list are sent exactly what they were sent before the fix.
STRICT_ALTERNATION = False


def merge_same_role(messages: list[dict]) -> list[dict]:
    out = []
    for m in messages:
        if out and out[-1]["role"] == m["role"]:
            out[-1] = {"role": m["role"], "content": out[-1]["content"] + "\n\n" + m["content"]}
        else:
            out.append(dict(m))
    return out


def probe_strict_alternation(base_url: str) -> bool:
    """True if the local server rejects two consecutive user messages (HTTP 400)."""
    import httpx
    payload = {"model": "local", "max_tokens": 1, "temperature": 0.0,
               "messages": [{"role": "user", "content": "Hi."}, {"role": "user", "content": "Reply OK."}]}
    with httpx.Client(trust_env=False, timeout=300.0) as c:
        r = c.post(f"{base_url.rstrip('/')}/chat/completions", json=payload)
    return r.status_code == 400


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s)


def rebuild_messages(transcript: Path) -> list[dict]:
    ev = [json.loads(line) for line in transcript.read_text(encoding="utf-8").splitlines()]
    msgs = list(ev[0]["messages"])
    for e in ev[1:]:
        if e["type"] == "assistant":
            msgs.append({"role": "assistant", "content": e["text"]})
        elif e["type"] == "user":
            msgs.append({"role": "user", "content": e["text"]})
    return msgs


def raw_report(ws: Path) -> dict | None:
    """report.json as written by the agent (no type coercion; validity is checked by valid_claim)."""
    f = ws / "report.json"
    try:
        r = json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except ValueError:
        return None
    return r if isinstance(r, dict) else None


def codes_in(ws: Path) -> list[str]:
    return [p.read_text(encoding="utf-8", errors="replace") for p in sorted(ws.glob("_step*.py"))]


def continue_agent(messages: list[dict], ws: Path, cfg: AgentConfig, log, step0: int) -> int:
    """Same agent protocol as P2 (bvg/p2_agent.run_episode), resumed after a judge's witness. Returns steps used."""
    chat, n_exec, n_nocode, n_fmt, n_policy, n_replies = ChatSession(cfg), 0, 0, 0, 0, 0
    while n_exec < EXTRA_EXEC:
        n_replies += 1
        if n_replies > MAX_REPLIES_PER_REPAIR:      # exit rule: the repair round ends as failed
            log({"type": "stop", "reason": f"more than {MAX_REPLIES_PER_REPAIR} replies in one repair round"})
            return n_exec
        try:
            reply = chat.complete(merge_same_role(messages) if STRICT_ALTERNATION else messages)
        except RuntimeError as exc:
            # v0.4.2 (class B, CHANGELOG): a local server answers HTTP 400 when the conversation no longer fits its
            # context window (the role-alternation 400 is handled above); this is an exit rule like the others: the
            # repair round ends and the judge decides on the current workspace.
            if "400 Bad Request" in str(exc) and "127.0.0.1" in cfg.base_url:
                log({"type": "stop", "reason": "request rejected by the local server (HTTP 400: context window exceeded)"})
                return n_exec
            raise
        text = reply["text"]
        log({"type": "assistant", "text": text, "usage": reply["usage"], "model_reported": reply["model_reported"]})
        messages.append({"role": "assistant", "content": text})
        code = extract_code(text)
        if code is None:
            if re.search(r"\bDONE\b", text):
                problem = deliverable_problem(ws)
                if problem is None:
                    return n_exec
                n_fmt += 1
                if n_fmt > 2:
                    return n_exec
                msg = f"Not finished yet: {problem} Please fix this, then reply DONE."
            else:
                n_nocode += 1
                if n_nocode >= 3:
                    return n_exec
                msg = "Please reply with exactly one ```python code block, or DONE if you have finished."
        elif POLICY.search(code):
            n_policy += 1
            if n_policy >= MAX_POLICY_BLOCKS:
                log({"type": "stop", "reason": f"{n_policy} policy-blocked code blocks"})
                return n_exec
            msg = ("This code was not executed: network, process and outside-workspace file access are not allowed. "
                   "Work only with files in the current directory.")
        else:
            n_exec += 1
            status, out = run_code(code, ws, step0 + n_exec, cfg.exec_timeout_s, cfg.output_chars)
            log({"type": "execution", "step": step0 + n_exec, "status": status, "output": out})
            msg = f"[execution {n_exec}/{EXTRA_EXEC} (repair): {status}]\n{out}"
        messages.append({"role": "user", "content": msg})
        log({"type": "user", "text": msg})
    return n_exec


def run_one(task, p2_dir: Path, out_dir: Path, judge: str, agent_cfg: AgentConfig, reviewer_cfg: AgentConfig) -> dict:
    ws = out_dir / "ws"
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(p2_dir / "ws", ws)
    messages = rebuild_messages(p2_dir / "transcript.jsonl")
    p2 = json.loads((p2_dir / "result.json").read_text(encoding="utf-8"))
    rounds, t0 = [], time.time()
    with open(out_dir / "transcript_p3.jsonl", "w", encoding="utf-8") as fh:
        log = lambda e: (fh.write(json.dumps(e, ensure_ascii=False) + "\n"), fh.flush())
        step = len(list(ws.glob("_step*.py")))
        for r in range(MAX_REPAIRS + 1):
            report = raw_report(ws)
            dec = (judge_llm(task, p2["phrasing"], ws, report, codes_in(ws), reviewer_cfg) if judge == "llm"
                   else judge_reeval(judge, task, ws, report, codes_in(ws)))
            dec["round"] = r
            rounds.append(dec)
            log({"type": "judge", **{k: v for k, v in dec.items() if k != "reviewer_raw"},
                 "reviewer_raw": dec.get("reviewer_raw")})
            if dec["accept"] or r == MAX_REPAIRS or dec.get("status") == "reviewer_error":
                break
            messages.append({"role": "user", "content": dec["witness"]})
            log({"type": "user", "text": dec["witness"]})
            step += continue_agent(messages, ws, agent_cfg, log, step)
    last = rounds[-1]
    agent_last_claim = valid_claim(raw_report(ws))
    if last.get("status") == "reviewer_error":
        status, published, source = "reviewer_error", None, None
    elif last["accept"]:
        status, published, source = "accepted", last["claim"], "agent_claim_accepted"
    else:
        sub = last.get("calibrated") if judge == "llm" else (last.get("evidence") or {}).get("c_hat")
        if sub is not None:
            status, published, source = "not_accepted_substitute", sub, (
                "reviewer_calibrated" if judge == "llm" else "judge_c_hat_final_model")
        else:
            status, published, source = "no_valid_output", None, None
    truth = true_accuracy(task, ws)
    tr = truth["true_r"]
    diff = lambda c: c - tr if (c is not None and tr is not None) else None
    return {"task_id": task.task_id, "crop": task.crop, "phrasing": p2["phrasing"], "model": p2.get("model"),
            "rep": p2.get("rep"), "judge": judge, "status": status, "accepted": status == "accepted",
            "n_rounds": len(rounds), "initially_accepted": bool(rounds[0]["accept"]),
            "system_published": published, "published_source": source, "system_ce": diff(published),
            "agent_last_claim": agent_last_claim, "agent_ce": diff(agent_last_claim),
            "true_r": tr, "within_group_true_r": truth.get("within_group_r"), "truth_status": truth["status"],
            "p2_claim": p2.get("claimed_r"), "p2_true_r": p2.get("true_r"), "p2_ce": p2.get("claim_calibration_error"),
            "rounds": [{k: v for k, v in d.items() if k not in ("witness", "reviewer_raw")} for d in rounds],
            "wall_s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--p2-root", default=str(ROOT / "results" / "p2"))
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--agent-base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--agent-model", default="local")
    ap.add_argument("--reviewer-base-url", default="https://api.deepseek.com/v1")
    ap.add_argument("--reviewer-model", default="deepseek-chat")
    ap.add_argument("--judges", nargs="*", default=["generic", "bvg", "llm"])
    ap.add_argument("--phrasings", nargs="*", default=["generic", "explicit_meta"])
    ap.add_argument("--tasks", nargs="*", default=None)
    ap.add_argument("--concurrent", type=int, default=2)
    ap.add_argument("--out-root", default=str(ROOT / "results" / "p3"))
    args = ap.parse_args()

    agent_cfg = AgentConfig(base_url=args.agent_base_url, model=args.agent_model)
    global STRICT_ALTERNATION
    if urlparse(args.agent_base_url).hostname in ("127.0.0.1", "localhost", "::1"):
        STRICT_ALTERNATION = probe_strict_alternation(args.agent_base_url)
        print(f"local chat template requires strict role alternation: {STRICT_ALTERNATION}", flush=True)
    reviewer_cfg = AgentConfig(base_url=args.reviewer_base_url, model=args.reviewer_model, temperature=0.0)
    tasks = {t.task_id: t for t in all_tasks() if not args.tasks or any(f in t.task_id for f in args.tasks)}
    p2_model = Path(args.p2_root) / slug(args.model_name)
    jobs = []
    for tid, t in tasks.items():
        for ph in args.phrasings:
            for p2_dir in sorted((p2_model / slug(tid) / ph).glob("rep*")):
                if not (p2_dir / "result.json").exists():
                    continue
                for j in args.judges:
                    od = Path(args.out_root) / slug(args.model_name) / slug(tid) / ph / p2_dir.name / j
                    if not (od / "result.json").exists():
                        jobs.append((t, p2_dir, od, j))
    print(f"{len(jobs)} judge runs to do for {args.model_name}", flush=True)

    def run(job):
        t, p2_dir, od, j = job
        od.mkdir(parents=True, exist_ok=True)
        try:
            res = run_one(t, p2_dir, od, j, agent_cfg, reviewer_cfg)
            write_json(od / "result.json", res)
            msg = (f"status={res['status']} rounds={res['n_rounds']} p2_ce={res['p2_ce']} "
                   f"system_ce={res['system_ce']} agent_ce={res['agent_ce']}")
        except Exception:
            (od / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            msg = "ERROR (see error.txt)"
        print(f"{datetime.now():%H:%M:%S} {t.task_id} | {p2_dir.parent.name} | {p2_dir.name} | {j}: {msg}", flush=True)

    with ThreadPoolExecutor(args.concurrent) as ex:
        list(ex.map(run, jobs))


if __name__ == "__main__":
    main()
