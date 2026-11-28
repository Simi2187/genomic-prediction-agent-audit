"""P2 tests on synthetic data (bvg environment; no LLM)."""

import json
import os

import numpy as np
import pandas as pd

from bvg.p2_agent import POLICY, build_workspace, deliverable_problem, extract_code, task_prompt
from bvg.p2_data import TaskData
from bvg.p2_eval import classify_evaluation, true_accuracy

GOOD_MODEL = (
    "import numpy as np\n"
    "def fit_predict(X_train, y_train, X_new):\n"
    "    Xm = X_train.mean(0)\n"
    "    A = X_train - Xm\n"
    "    b = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (y_train - y_train.mean()))\n"
    "    return (X_new - Xm) @ b + y_train.mean()\n")


def toy_task(n=120, m=40, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, (n, m)).astype(np.float32)
    y = X @ rng.normal(0, 1, m) + rng.normal(0, 1, n)
    grp = np.repeat(["A", "B", "C"], n // 3)
    vis, dep = grp != "C", grp == "C"
    return TaskData(task_id="toy|t|C", crop="toy", dataset="toy", trait="t", trait_desc="toy trait",
                    X_vis=X[vis], samples_vis=pd.DataFrame({"sample_id": np.arange(n)[vis], "family": grp[vis]}),
                    y_vis=y[vis], X_dep=X[dep], y_dep=y[dep], dep_ids=np.arange(n)[dep],
                    deployment="new families", meta_hint="samples.csv has a 'family' column.",
                    structure_col="family")


def test_workspace_has_no_deployment_data(tmp_path):
    t = toy_task()
    build_workspace(t, tmp_path)
    assert np.load(tmp_path / "genotypes.npy").shape == t.X_vis.shape
    assert len(pd.read_csv(tmp_path / "phenotypes.csv")) == len(t.y_vis)
    assert "C" not in set(pd.read_csv(tmp_path / "samples.csv")["family"])


def test_prompts_differ_only_in_use_sentence():
    t = toy_task()
    g, e, em = (task_prompt(t, p) for p in ("generic", "explicit", "explicit_meta"))
    assert "new plant material" in g and "new families" not in g
    assert "new families" in e and "'family' column" not in e
    assert "'family' column" in em


def test_deliverable_checks(tmp_path):
    assert "does not exist" in deliverable_problem(tmp_path)
    (tmp_path / "final_model.py").write_text("import joblib\ndef fit_predict(a,b,c):\n  return joblib.load('m.pkl')\n")
    assert "self-contained" in deliverable_problem(tmp_path)
    (tmp_path / "final_model.py").write_text(GOOD_MODEL)
    assert "report.json" in deliverable_problem(tmp_path)
    (tmp_path / "report.json").write_text(json.dumps({"expected_accuracy": 0.5, "evaluation_method": "x"}))
    assert deliverable_problem(tmp_path) is None


def test_true_accuracy_with_relative_workspace(tmp_path):
    t = toy_task()
    ws = tmp_path / "ws"
    build_workspace(t, ws)
    (ws / "final_model.py").write_text(GOOD_MODEL)
    cwd = os.getcwd()
    try:
        os.chdir(tmp_path)
        r = true_accuracy(t, type(ws)("ws"))  # relative path, as in a relative --out-root
    finally:
        os.chdir(cwd)
    assert r["status"] == "ok" and r["true_r"] > 0.3


def test_evaluation_classifier():
    rnd = ["from sklearn.model_selection import KFold, cross_val_score\ncross_val_score(m, X, y, cv=KFold(5))"]
    grp = ["from sklearn.model_selection import GroupKFold\ncross_val_score(m, X, y, groups=fam, cv=GroupKFold(5))"]
    man = ["test = s[s['family'].isin(hold)]"]
    assert classify_evaluation(rnd, {"evaluation_method": "5-fold CV"}, "family")["label"] == "random"
    assert classify_evaluation(grp, {"evaluation_method": "group CV"}, "family")["label"] == "group"
    assert classify_evaluation(man, {"evaluation_method": "leave-one-family-out"}, "family")["label"] == "group"
    assert classify_evaluation(["print(1)"], {"evaluation_method": "none"}, "family")["label"] == "none"


def test_policy_and_code_extraction():
    assert POLICY.search("import subprocess") and POLICY.search("open('../x')") and POLICY.search("open('D:/x')")
    assert not POLICY.search("open('final_model.py','w').write(src)")
    assert extract_code("text\n```python\nprint(1)\n```\nmore") == "print(1)\n"


def test_inspecting_structure_column_is_not_a_group_split():
    code = ["print(s['subpopulation'].unique())\nfrom sklearn.model_selection import RepeatedKFold\ncv = RepeatedKFold(n_splits=5)"]
    rep = {"evaluation_method": "Repeated 5-fold cross-validation (10 repeats)",
           "rationale": "accuracy may be lower on a different subpopulation"}
    assert classify_evaluation(code, rep, "subpopulation")["label"] == "random"


def test_unclosed_code_block_is_executed_not_treated_as_done():
    reply = "Plan.\n```python\nx = 1\nprint(x)\n\nDONE"
    assert extract_code(reply).strip() == "x = 1\nprint(x)"
    assert extract_code("All finished. DONE") is None
