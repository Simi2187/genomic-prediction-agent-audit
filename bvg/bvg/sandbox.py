"""Run candidate prediction programs in process or in a subprocess."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

RUNNER = Path(__file__).with_name("_runner.py")


def load_fn(src: str):
    ns: dict = {}
    exec(compile(src, "<candidate>", "exec"), ns)
    fn = ns.get("fit_predict")
    if not callable(fn):
        raise ValueError("candidate does not define fit_predict")
    return fn


def run_inprocess(src: str, X: np.ndarray, y: np.ndarray, jobs) -> list[np.ndarray | None]:
    fn = load_fn(src)
    preds = []
    for _view, tr, te in jobs:
        try:
            preds.append(np.asarray(fn(X[tr], y[tr], X[te]), dtype=float).ravel())
        except Exception:  # a failing candidate scores 0 on that split
            preds.append(None)
    return preds


def run_isolated(src: str, X_path: Path, y: np.ndarray, jobs, timeout_s: float = 300.0) -> dict:
    """Execute a candidate on all jobs in one subprocess. Returns preds, stderr and timing."""
    with tempfile.TemporaryDirectory(prefix="bvg_cand_") as tmp:
        tmp = Path(tmp)
        (tmp / "candidate.py").write_text(src, encoding="utf-8")
        arrays = {}
        for k, (_view, tr, te) in enumerate(jobs):
            arrays[f"tr{k}"] = tr
            arrays[f"te{k}"] = te
            arrays[f"ytr{k}"] = y[tr]          # training phenotypes only
        np.savez(tmp / "jobs.npz", n=len(jobs), **arrays)
        t0 = time.time()
        try:
            # Decode child output as UTF-8 with replacement: with the locale codec (GBK on Chinese
            # Windows) an undecodable byte left stderr as None and crashed a P1 run (CHANGELOG v0.2.3).
            env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
            proc = subprocess.run([sys.executable, str(RUNNER), str(tmp), str(X_path)], capture_output=True,
                                  encoding="utf-8", errors="replace", timeout=timeout_s, cwd=tmp, env=env)
            status = "ok" if proc.returncode == 0 else "error"
            stderr = (proc.stderr or "")[-2000:]
        except subprocess.TimeoutExpired:
            status, stderr = "timeout", ""
        elapsed = time.time() - t0
        preds: list[np.ndarray | None] = [None] * len(jobs)
        out = tmp / "preds.npz"
        if out.exists():
            with np.load(out) as z:
                for k in range(len(jobs)):
                    if f"p{k}" in z:
                        preds[k] = np.array(z[f"p{k}"])
        info = json.loads((tmp / "status.json").read_text()) if (tmp / "status.json").exists() else {}
    return {"preds": preds, "status": status, "stderr": stderr, "elapsed_s": elapsed, "runner": info}
