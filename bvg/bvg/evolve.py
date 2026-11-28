"""Run P1 evolutionary search over candidate prediction programs."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .llm import ChatClient, extract_code
from .protocol import Scenario, score_predictions, split_jobs
from .sandbox import run_isolated
from .selection import concat_splits, decide, paired_diffs

CONDITIONS = {"S1": ("s1", "raw"), "S1G": ("s1", "gated"),
              "BVG": ("bvg", "gated"), "BVGR": ("bvg", "raw")}

# Static workspace-isolation screen: candidate code may not touch files, processes or the network.
FORBIDDEN = re.compile(r"\b(open|exec|eval|__import__|compile)\s*\(|\b(os|sys|subprocess|socket|shutil|pathlib|"
                       r"requests|urllib|httpx|glob|pickle|joblib)\b|read_csv|np\.load|numpy\.load|loadtxt")

SYSTEM = (
    "You are an expert machine-learning scientist working on genomic prediction for plant breeding. "
    "You improve Python programs. Reply with a brief rationale and exactly one ```python code block."
)

TASK = """Task: improve a genomic prediction program for rice.
The program must define

    def fit_predict(X_train, y_train, X_test) -> numpy array of predictions for X_test

X_* are float arrays of shape (n, m) with SNP genotypes coded 0/1/2 (m is about {m}); y_train is a
quantitative trait (a different trait in different evaluations). Allowed imports: numpy, scipy,
scikit-learn. No file, network or process access. Each call must finish within about {time_budget} seconds
on a CPU with n of about 300.

Score: Pearson correlation between predictions and true phenotypes on held-out individuals,
averaged over several held-out evaluations and traits. Higher is better.

Current program (score {score:.4f}):
```python
{code}
```

Best programs so far (score):
{leaderboard}
{feedback}
Propose an improved program. /no_think"""


@dataclass
class Candidate:
    cid: int
    parent: int | None
    code: str
    fitness: float = float("-inf")
    scores: dict = field(default_factory=dict)
    status: str = "new"
    splits: dict = field(default_factory=dict)
    gate: dict | None = None
    error: str = ""


class Evolver:
    def __init__(self, scenarios: list[Scenario], X_path: Path, condition: str, llm: ChatClient,
                 out_dir: Path, archive_size: int = 8, timeout_s: float = 600.0, time_budget: int = 30,
                 seed: int = 0, n_parallel: int = 4, m: int = 0):
        assert condition in CONDITIONS
        self.scenarios, self.X_path, self.condition, self.llm = scenarios, X_path, condition, llm
        self.view, self.rule = CONDITIONS[condition]
        self.out_dir = out_dir
        self.archive_size, self.timeout_s, self.time_budget = archive_size, timeout_s, time_budget
        self.rng = np.random.default_rng(seed)
        self.n_parallel, self.m = n_parallel, m
        self.archive: list[Candidate] = []
        self.last_failure: tuple[str, str] | None = None
        self.next_id = 0
        self.log = open(out_dir / "candidates.jsonl", "a", encoding="utf-8")

    # ----- evaluation -------------------------------------------------------------------------
    def evaluate(self, cand: Candidate) -> Candidate:
        if FORBIDDEN.search(cand.code):
            cand.status = "rejected_policy"
            return cand

        def one(sc: Scenario):
            jobs = split_jobs(sc)
            run = run_isolated(cand.code, self.X_path, sc.y, jobs, self.timeout_s)
            res = score_predictions(sc, jobs, run["preds"])
            status = run["status"]
            n_err = run["runner"].get("n_errors", 0)
            if status == "ok" and n_err:  # the subprocess exited cleanly but fit_predict raised
                status = "candidate_error" if n_err == len(jobs) else "partial_error"
            errs = run["runner"].get("errors") or []
            trace = errs[0]["trace"] if errs else run["stderr"]
            res.update(status=status, elapsed_s=run["elapsed_s"], stderr=trace[-600:])
            return sc.name, res

        with ThreadPoolExecutor(self.n_parallel) as ex:
            per = dict(ex.map(one, self.scenarios))
        statuses = {r["status"] for r in per.values()}
        cand.splits = concat_splits([per[sc.name] for sc in self.scenarios])
        cand.scores = {
            "per_scenario": {k: {kk: vv for kk, vv in v.items() if kk != "splits"} for k, v in per.items()},
            "s1": float(np.mean([r["s1_mean"] for r in per.values()])),
            "bvg": float(np.mean([r["bvg_mean"] for r in per.values()])),
            "truth": float(np.mean([r["truth_mean"] for r in per.values()])),
        }
        cand.status = "ok" if statuses == {"ok"} else "/".join(sorted(statuses))
        if cand.status != "ok":
            cand.error = next((r["stderr"] for r in per.values() if r["status"] != "ok" and r["stderr"]), "")
        cand.fitness = cand.scores["s1"] if self.view == "s1" else cand.scores["bvg"]
        return cand

    # ----- archive ----------------------------------------------------------------------------
    def _admit(self, cand: Candidate, parent: Candidate | None) -> bool:
        if cand.status not in ("ok",) or not np.isfinite(cand.fitness):
            return False
        if parent is not None and self.rule == "gated":
            cand.gate = decide(paired_diffs(cand.splits, parent.splits, self.view), "gated")
            if not cand.gate["accept"]:
                return False
        self.archive.append(cand)
        self.archive.sort(key=lambda c: c.fitness, reverse=True)
        admitted = cand in self.archive[: self.archive_size]
        self.archive = self.archive[: self.archive_size]
        return admitted

    def _pick_parent(self) -> Candidate:
        w = 1.0 / (np.arange(len(self.archive)) + 1.0)
        return self.archive[int(self.rng.choice(len(self.archive), p=w / w.sum()))]

    def _record(self, cand: Candidate, admitted: bool, llm_meta: dict | None, iteration: int) -> None:
        rec = {"iteration": iteration, "cid": cand.cid, "parent": cand.parent, "condition": self.condition,
               "status": cand.status, "fitness": cand.fitness, "admitted": admitted,
               "s1": cand.scores.get("s1"), "bvg": cand.scores.get("bvg"), "truth": cand.scores.get("truth"),
               "gate": cand.gate, "splits": cand.splits, "error": cand.error,
               "per_scenario": cand.scores.get("per_scenario"), "code": cand.code,
               "llm": llm_meta, "time": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.log.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")
        self.log.flush()

    # ----- main loop --------------------------------------------------------------------------
    def seed(self, code: str) -> None:
        cand = self.evaluate(Candidate(self._new_id(), None, code))
        admitted = self._admit(cand, None)
        self._record(cand, admitted, None, 0)
        if not admitted:
            raise RuntimeError(f"seed program failed: {cand.status}")

    def _new_id(self) -> int:
        self.next_id += 1
        return self.next_id

    def step(self, iteration: int) -> Candidate:
        parent = self._pick_parent()
        board = "\n".join(f"- {c.fitness:.4f}" for c in self.archive[:5])
        feedback = ""
        if self.last_failure:
            status, err = self.last_failure
            feedback = f"\nYour previous attempt failed ({status}). Error tail:\n{err[-500:]}\nAvoid this error.\n"
        prompt = TASK.format(m=self.m, time_budget=self.time_budget, score=parent.fitness,
                             code=parent.code, leaderboard=board, feedback=feedback)
        reply = self.llm.chat(SYSTEM, prompt)
        code = extract_code(reply["text"])
        meta = {"usage": reply["usage"], "latency_s": reply["latency_s"]}
        if code is None:
            cand = Candidate(self._new_id(), parent.cid, reply["text"][:2000], status="no_code")
            self._record(cand, False, meta, iteration)
            return cand
        cand = self.evaluate(Candidate(self._new_id(), parent.cid, code))
        admitted = self._admit(cand, parent)
        self.last_failure = (cand.status, cand.error) if cand.status != "ok" else None
        self._record(cand, admitted, meta, iteration)
        return cand

    def run(self, iterations: int) -> None:
        for it in range(1, iterations + 1):
            c = self.step(it)
            best = self.archive[0]
            print(f"[{self.condition}] it={it:3d} status={c.status:16s} fit={c.fitness:+.4f} "
                  f"truth={c.scores.get('truth', float('nan')):+.4f} | best fit={best.fitness:+.4f} "
                  f"truth={best.scores['truth']:+.4f}", flush=True)
