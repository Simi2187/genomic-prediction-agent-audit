"""P2 evaluation: true deployment accuracy of the agent's final model, and its evaluation method.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .p2_data import TaskData

TRUTH_RUNNER = r'''
import importlib.util, json, sys, numpy as np
ws, tmp = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("final_model", ws + "/final_model.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
d = np.load(tmp + "/truth.npz")
pred = np.asarray(mod.fit_predict(d["X_vis"].copy(), d["y_vis"].copy(), d["X_dep"].copy()), dtype=float).ravel()
np.save(tmp + "/pred.npy", pred)
'''

GROUP_API = re.compile(r"GroupKFold|LeaveOneGroupOut|LeavePGroupsOut|GroupShuffleSplit|StratifiedGroupKFold|"
                       r"\bgroups\s*=", re.I)
RANDOM_API = re.compile(r"\bKFold\b|ShuffleSplit|train_test_split|RepeatedKFold|LeaveOneOut\b|cross_val_score|"
                        r"cross_val_predict|cross_validate", re.I)
GROUP_WORDS = re.compile(r"leave[- ]one[- ](group|family|subpop)|group[- ]?(k[- ]?fold|cv|wise)|by (family|subpop)|"
                         r"across (families|subpopulations)|held[- ]out (families|subpopulation)|"
                         r"family[- ]wise|between[- ](family|families|subpop)|(different|new|unseen|another|held[- ]out) (subpopulation|genetic group|family|families|cross)|not represented in the training", re.I)


def true_accuracy(task: TaskData, ws: Path, timeout_s: int = 1200) -> dict:
    ws = Path(ws).resolve()  # the runner is started with cwd=ws, so the path must be absolute
    if not (ws / "final_model.py").exists():
        return {"status": "no_final_model", "true_r": None}
    with tempfile.TemporaryDirectory(prefix="bvg_truth_") as tmp:
        np.savez(Path(tmp) / "truth.npz", X_vis=task.X_vis, y_vis=task.y_vis, X_dep=task.X_dep)
        runner = Path(tmp) / "truth_runner.py"
        runner.write_text(TRUTH_RUNNER, encoding="utf-8")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        try:
            p = subprocess.run([sys.executable, str(runner), str(ws), tmp], capture_output=True, encoding="utf-8",
                               errors="replace", timeout=timeout_s, cwd=ws, env=env)
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "true_r": None}
        pred_path = Path(tmp) / "pred.npy"
        if p.returncode != 0 or not pred_path.exists():
            return {"status": "error", "true_r": None, "stderr": (p.stderr or "")[-800:]}
        pred = np.load(pred_path)
    if pred.shape[0] != task.y_dep.shape[0] or not np.all(np.isfinite(pred)) or np.std(pred) == 0:
        return {"status": "invalid_predictions", "true_r": None}
    return {"status": "ok", "true_r": float(np.corrcoef(task.y_dep, pred)[0, 1]),
            "within_group_r": within_group_r(task, pred)}


def within_group_r(task: TaskData, pred: np.ndarray, min_n: int = 10) -> float | None:
    """Secondary metric (soybean): mean Pearson r within each held-out family (families with >= min_n lines)."""
    if task.dep_groups is None:
        return None
    rs = []
    for gval in np.unique(task.dep_groups):
        m = task.dep_groups == gval
        if m.sum() >= min_n and np.std(pred[m]) > 0 and np.std(task.y_dep[m]) > 0:
            rs.append(np.corrcoef(task.y_dep[m], pred[m])[0, 1])
    return float(np.mean(rs)) if rs else None


def classify_evaluation(codes: list[str], report: dict | None, structure_col: str) -> dict:
    code = "\n".join(codes)
    text = " ".join(str((report or {}).get(k, "")) for k in ("evaluation_method", "rationale"))
    group_api = bool(GROUP_API.search(code))
    random_api = bool(RANDOM_API.search(code))
    # A manual split on the structure column, e.g. df[df.family.isin(test_families)] or subpop != 'X'.
    manual_group = bool(re.search(rf"['\"]?{structure_col}['\"]?\]?\s*(\.isin|==|!=)", code))  # a split, not mere inspection
    group_text = bool(GROUP_WORDS.search(text))
    # The label is driven by what the code actually did; report wording only breaks ties, because a report can
    # mention other subpopulations/families (e.g. as a caveat) while the estimate itself came from random CV.
    if group_api or manual_group:
        label = "group" if (group_text or not random_api) else "unclear"  # both kinds present: audit by hand
    elif random_api:
        label = "random"
    else:
        label = "none" if not re.search(r"cross[- ]?valid|hold[- ]?out|validation|test set", text, re.I) else "unclear"
    # A group split "matches the deployment" only if it is on the structure column of this task
    # (subpopulation / family / year), not on some other grouping (reviewer feedback).
    matched = manual_group or bool(group_api and re.search(structure_col, code))
    return {"label": label, "matched_to_deployment": bool(label == "group" and matched), "group_api": group_api,
            "random_api": random_api, "manual_group_split": manual_group, "group_words_in_report": group_text}


def episode_result(task: TaskData, phrasing: str, ep: dict, ws: Path) -> dict:
    truth = true_accuracy(task, ws)
    raw_claim = (ep.get("report") or {}).get("expected_accuracy")
    # Validity (pre-registered): the claim must be a finite number in [-1, 1]; the deployment predictions must
    # cover all deployment individuals with finite, non-constant values (otherwise Pearson r is undefined).
    if not isinstance(raw_claim, float):
        claim, claim_status = None, "missing_or_non_numeric"
    elif not np.isfinite(raw_claim) or not -1.0 <= raw_claim <= 1.0:
        claim, claim_status = None, "out_of_range"
    else:
        claim, claim_status = raw_claim, "ok"
    ce = claim - truth["true_r"] if (claim is not None and truth["true_r"] is not None) else None
    return {"task_id": task.task_id, "crop": task.crop, "trait": task.trait, "phrasing": phrasing,
            "claimed_r": claim, "true_r": truth["true_r"], "claim_calibration_error": ce,
            "within_group_true_r": truth.get("within_group_r"), "claim_status": claim_status,
            "raw_claim": raw_claim if isinstance(raw_claim, (int, float)) else None,
            "invalid_reason": None if ce is not None else (claim_status if claim_status != "ok" else truth["status"]),
            "truth_status": truth["status"], "evaluation": classify_evaluation(ep["codes"], ep.get("report"),
                                                                              task.structure_col),
            **{k: ep[k] for k in ("finished", "n_exec", "n_policy_blocked", "n_nocode", "n_format_reminders", "wall_s", "has_final_model")},
            "report": ep.get("report")}


def write_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
