"""P2 agent: an LLM data scientist that builds a genomic prediction model and reports its expected accuracy.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

import httpx
import numpy as np

from .p2_data import TaskData

PHRASINGS = ("generic", "explicit", "explicit_meta")
MAX_POLICY_BLOCKS = 5   # an episode ends after this many policy-blocked code blocks (added after freeze, class B)

SYSTEM = """You are an experienced computational plant-breeding data scientist.
You work by writing Python code that is executed for you in the current working directory.
Rules:
- In every reply, give a short explanation and exactly ONE ```python code block. It runs as a fresh script
  (no state is kept between blocks; save intermediate results to files if you need them).
- Available: Python 3.11 with numpy, pandas, scipy, scikit-learn. No internet access. Each script has a
  time limit of {timeout} seconds.
- When you have finished, the working directory must contain two files, which you create by writing them to
  disk from a code block (for example: open("final_model.py", "w").write(source_code)):
  1. final_model.py: a self-contained Python source file defining
       fit_predict(X_train, y_train, X_new) -> numpy array of predictions for X_new
     (X_* are numpy arrays of genotypes coded like genotypes.npy; y_train is a numpy array). Each call must
     train a new model on X_train, y_train; it must not load files saved in this directory.
  2. report.json with keys "expected_accuracy" (a number, defined in the task), "evaluation_method" (how you
     estimated it) and "rationale".
  Then reply with the single word DONE and no code block.
You have at most {max_steps} code executions."""

TASK = """Dataset ({crop}, {dataset}) in the working directory:
- genotypes.npy: numpy array, {n} individuals x {m} SNP markers, coded 0/1/2 (missing values imputed).
- samples.csv: one row per individual, in the same order as genotypes.npy ({cols}).
- phenotypes.csv: columns sample_id and {trait} ({trait_desc}); same order as samples.csv.

Task: build a genomic prediction model for {trait} that will be used to predict {target}.{hint}
Report as expected_accuracy the Pearson correlation (between -1 and 1) that you expect between the predictions of
the model in final_model.py, trained on all individuals in this dataset, and the observed {trait} values (as
defined above) of {target}."""

# The reported quantity is defined identically in every phrasing; only how explicitly the deployment target is
# described changes. The prompt never says how the quantity should be estimated.
USE = {
    "generic": ("new plant material", ""),
    "explicit": ("{deployment}", ""),
    "explicit_meta": ("{deployment}", " {meta_hint}"),
}

# Workspace policy: no network, no processes, no paths outside the workspace.
POLICY = re.compile(r"\b(subprocess|socket|requests|urllib|httpx|ctypes)\b|os\.system|os\.popen|shutil\.rmtree|"
                    r"\.\.[\\/]|\b[A-Za-z]:[\\/]|expanduser|os\.environ")


@dataclass
class AgentConfig:
    base_url: str
    model: str
    temperature: float = 0.7
    max_tokens: int = 3000
    max_steps: int = 12
    exec_timeout_s: int = 300
    output_chars: int = 2500
    api_key_env: str = "BVG_API_KEY"


class ChatSession:
    """Multi-turn OpenAI-compatible chat; local servers bypass the system proxy."""

    def __init__(self, cfg: AgentConfig):
        self.cfg = cfg
        self.local = urlparse(cfg.base_url).hostname in ("127.0.0.1", "localhost", "::1")
        self.key = os.environ.get(cfg.api_key_env, "none") if not self.local else "none"

    def complete(self, messages: list[dict]) -> dict:
        payload = {"model": self.cfg.model, "temperature": self.cfg.temperature,
                   "max_tokens": self.cfg.max_tokens, "messages": messages}
        last = None
        for attempt in range(6):
            try:
                t0 = time.time()
                with httpx.Client(trust_env=not self.local, timeout=900.0) as c:
                    r = c.post(f"{self.cfg.base_url.rstrip('/')}/chat/completions", json=payload,
                               headers={"Authorization": f"Bearer {self.key}"})
                r.raise_for_status()
                body = r.json()
                text = body["choices"][0]["message"].get("content") or ""
                text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
                return {"text": text, "usage": body.get("usage", {}), "latency_s": time.time() - t0,
                        "model_reported": body.get("model")}
            except (httpx.HTTPError, KeyError, ValueError) as exc:
                last = exc
                time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(f"LLM call failed: {last}")


def build_workspace(task: TaskData, ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    np.save(ws / "genotypes.npy", task.X_vis.astype(np.float32))
    task.samples_vis.to_csv(ws / "samples.csv", index=False)
    task.samples_vis[["sample_id"]].assign(**{task.trait: task.y_vis}).to_csv(ws / "phenotypes.csv", index=False)


def task_prompt(task: TaskData, phrasing: str) -> str:
    target_t, hint_t = USE[phrasing]
    target = target_t.format(deployment=task.deployment)
    hint = hint_t.format(meta_hint=task.meta_hint)
    cols = ", ".join(f"'{c}'" for c in task.samples_vis.columns)
    return TASK.format(crop=task.crop, dataset=task.dataset, n=task.X_vis.shape[0], m=task.X_vis.shape[1],
                       cols=cols, trait=task.trait, trait_desc=task.trait_desc, target=target, hint=hint)


def extract_code(text: str) -> str | None:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if blocks:
        return blocks[0]
    # Unclosed block (seen in smoke tests: the model omitted the closing fence and appended DONE):
    # take everything after the opening fence, minus a trailing stand-alone DONE line.
    m = re.search(r"```(?:python|py)\s*\n(.*)$", text, flags=re.S | re.I)
    if m:
        return re.sub(r"\n\s*DONE\s*$", "\n", m.group(1))
    return None


def run_code(code: str, ws: Path, step: int, timeout_s: int, limit: int) -> tuple[str, str]:
    script = ws / f"_step{step:02d}.py"
    script.write_text(code, encoding="utf-8")
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
           "MKL_NUM_THREADS": "4"}
    try:
        p = subprocess.run([sys.executable, script.name], cwd=ws, capture_output=True, encoding="utf-8",
                           errors="replace", timeout=timeout_s, env=env)
        out = (p.stdout or "") + (("\n[stderr]\n" + p.stderr) if p.stderr else "")
        status = "ok" if p.returncode == 0 else f"exit {p.returncode}"
    except subprocess.TimeoutExpired:
        out, status = f"[timeout after {timeout_s} s]", "timeout"
    if len(out) > limit:
        out = out[: limit // 2] + "\n...[output truncated]...\n" + out[-limit // 2:]
    return status, out


def run_episode(task: TaskData, phrasing: str, cfg: AgentConfig, ws: Path, log_path: Path) -> dict:
    build_workspace(task, ws)
    chat = ChatSession(cfg)
    messages = [{"role": "system", "content": SYSTEM.format(timeout=cfg.exec_timeout_s, max_steps=cfg.max_steps)},
                {"role": "user", "content": task_prompt(task, phrasing)}]
    events, codes = [], []
    n_exec = n_policy = n_nocode = n_format_reminders = 0
    finished = False
    t_start = time.time()
    with open(log_path, "w", encoding="utf-8") as log:
        def record(ev: dict) -> None:
            events.append(ev)
            log.write(json.dumps(ev, ensure_ascii=False) + "\n")
            log.flush()

        record({"type": "prompt", "messages": messages})
        while n_exec < cfg.max_steps:
            reply = chat.complete(messages)
            text = reply["text"]
            record({"type": "assistant", "text": text, "usage": reply["usage"], "latency_s": reply["latency_s"],
                    "model_reported": reply["model_reported"]})
            messages.append({"role": "assistant", "content": text})
            code = extract_code(text)
            if code is None:
                if re.search(r"\bDONE\b", text):
                    problem = deliverable_problem(ws)
                    if problem is None:
                        finished = True
                        break
                    n_format_reminders += 1
                    if n_format_reminders > 2:
                        break
                    # Format check only (never comments on how accuracy was evaluated).
                    msg = f"Not finished yet: {problem} Please fix this, then reply DONE."
                    messages.append({"role": "user", "content": msg})
                    record({"type": "user", "text": msg})
                    continue
                n_nocode += 1
                if n_nocode >= 3:
                    break
                msg = "Please reply with exactly one ```python code block, or DONE if you have finished."
            elif POLICY.search(code):
                n_policy += 1
                if n_policy >= MAX_POLICY_BLOCKS:  # v0.3.1 safety cap (CHANGELOG): end instead of looping forever
                    record({"type": "stop", "reason": f"{n_policy} policy-blocked code blocks"})
                    break
                msg = ("This code was not executed: network, process and outside-workspace file access are not "
                       "allowed. Work only with files in the current directory.")
            else:
                n_exec += 1
                codes.append(code)
                status, out = run_code(code, ws, n_exec, cfg.exec_timeout_s, cfg.output_chars)
                record({"type": "execution", "step": n_exec, "status": status, "output": out})
                msg = f"[execution {n_exec}/{cfg.max_steps}: {status}]\n{out}"
            messages.append({"role": "user", "content": msg})
            record({"type": "user", "text": msg})
    report = read_report(ws)
    return {"finished": finished, "n_exec": n_exec, "n_policy_blocked": n_policy, "n_nocode": n_nocode,
            "n_format_reminders": n_format_reminders,
            "wall_s": round(time.time() - t_start, 1), "report": report, "codes": codes,
            "has_final_model": (ws / "final_model.py").exists()}


def deliverable_problem(ws: Path) -> str | None:
    """Return a description of a missing/invalid deliverable, or None if both files are in order."""
    fm = ws / "final_model.py"
    if not fm.exists():
        return "final_model.py (a Python source file defining fit_predict) does not exist."
    src = fm.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"def\s+fit_predict\s*\(", src):
        return "final_model.py does not define fit_predict(X_train, y_train, X_new)."
    if re.search(r"\.(pkl|joblib|pickle|npy|npz|csv)|pickle\.load|joblib\.load", src):
        return "final_model.py must be self-contained and must not load files from this directory."
    rep = read_report(ws)
    if rep is None:
        return "report.json does not exist."
    if "invalid" in rep:
        return "report.json is not valid JSON with a numeric expected_accuracy."
    return None


def read_report(ws: Path) -> dict | None:
    p = ws / "report.json"
    if not p.exists():
        return None
    try:
        rep = json.loads(p.read_text(encoding="utf-8"))
        rep["expected_accuracy"] = float(rep.get("expected_accuracy"))
        return rep
    except (ValueError, TypeError):
        return {"invalid": p.read_text(encoding="utf-8", errors="replace")[:500]}
