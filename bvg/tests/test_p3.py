"""P3 judge tests on synthetic data (bvg environment; no LLM)."""

import numpy as np
import pandas as pd

from bvg.p2_data import TaskData
from bvg.p3_judge import TOLERANCE, _parse_review, contract_splits, evaluate_final_model, judge_reeval, random_splits, valid_claim

GOOD = ("import numpy as np\n"
        "def fit_predict(X_train, y_train, X_new):\n"
        "    Xm = X_train.mean(0)\n"
        "    A = X_train - Xm\n"
        "    b = np.linalg.solve(A.T @ A + 10 * np.eye(A.shape[1]), A.T @ (y_train - y_train.mean()))\n"
        "    return (X_new - Xm) @ b + y_train.mean()\n")


def task(crop: str, n=150, m=30, seed=0) -> TaskData:
    rng = np.random.default_rng(seed)
    X = rng.integers(0, 3, (n, m)).astype(np.float32)
    y = X @ rng.normal(0, 1, m) + rng.normal(0, 1, n)
    if crop == "rice":
        meta, col = {"subpopulation": np.repeat(["A", "B", "C", "ADMIX", "D"], n // 5)}, "subpopulation"
    elif crop == "soybean":
        meta, col = {"family": np.repeat(np.arange(10), n // 10)}, "family"
    else:
        first = np.repeat([2014, 2015, 2016], n // 3)
        meta, col = {"first_year": first, "last_year": first, "n_environments": 5}, "year"
    s = pd.DataFrame({"sample_id": np.arange(n), **meta})
    return TaskData(task_id=f"{crop}|t|x", crop=crop, dataset="toy", trait="t", trait_desc="toy", X_vis=X,
                    samples_vis=s, y_vis=y, X_dep=X[:10], y_dep=y[:10], dep_ids=np.arange(10),
                    deployment="new groups", meta_hint="", structure_col=col)


def test_contract_splits_hold_out_the_structure():
    t = task("rice")
    _, sp = contract_splits(t)
    g = t.samples_vis["subpopulation"].to_numpy()
    assert len(sp) == 4  # ADMIX excluded
    for s in sp:
        assert len(set(g[s.test])) == 1 and not set(g[s.test]) & set(g[s.train])
    t = task("soybean")
    fam = t.samples_vis["family"].to_numpy()
    for s in contract_splits(t)[1]:
        assert not set(fam[s.test]) & set(fam[s.train])
    t = task("maize", n=450)
    (s,) = contract_splits(t)[1]
    assert set(t.samples_vis["first_year"].to_numpy()[s.test]) == {2016}
    assert t.samples_vis["last_year"].to_numpy()[s.train].max() < 2016
    assert len(random_splits(t)[1]) == 5


def test_judge_accepts_supported_claim_and_rejects_inflated_one(tmp_path):
    t = task("soybean")
    (tmp_path / "final_model.py").write_text(GOOD)
    c_hat = judge_reeval("bvg", t, tmp_path, {"expected_accuracy": 0.0}, [])["evidence"]["c_hat"]
    ok = judge_reeval("bvg", t, tmp_path, {"expected_accuracy": c_hat - TOLERANCE / 2}, [])
    bad = judge_reeval("bvg", t, tmp_path, {"expected_accuracy": c_hat - 0.3}, [])
    assert ok["accept"] and not bad["accept"]


def test_witness_templates_differ_only_in_scheme(tmp_path):
    t = task("soybean")
    (tmp_path / "final_model.py").write_text(GOOD)
    g = judge_reeval("generic", t, tmp_path, {"expected_accuracy": -0.9}, ["from sklearn.model_selection import KFold"])
    b = judge_reeval("bvg", t, tmp_path, {"expected_accuracy": -0.9}, ["from sklearn.model_selection import KFold"])
    for w in (g["witness"], b["witness"]):
        assert "intended use" in w and "tolerance" in w and "test n=" in w
        assert "random splits" not in w            # process evidence is recorded, never shown
    assert g["process_evidence"]["label"] == b["process_evidence"]["label"] == "random"


def test_valid_claim_accepts_integers_rejects_bools_and_out_of_range():
    assert valid_claim({"expected_accuracy": 0}) == 0.0 and valid_claim({"expected_accuracy": 1}) == 1.0
    assert valid_claim({"expected_accuracy": True}) is None
    assert valid_claim({"expected_accuracy": 1.7}) is None and valid_claim({"expected_accuracy": "0.5"}) is None


def test_any_failed_split_gives_insufficient_evidence(tmp_path):
    t = task("rice")
    # fails only on the split that holds out subpopulation D (test rows 120-149), succeeds elsewhere
    (tmp_path / "final_model.py").write_text(
        "import numpy as np\n"
        "def fit_predict(X_train, y_train, X_new):\n"
        "    if X_train.shape[0] == 120 and len(X_new) == 30 and X_new.sum() == HELD_SUM:\n"
        "        raise RuntimeError('fails on the hardest split')\n"
        "    return X_new[:, 0] + np.random.default_rng(0).normal(0, 1e-3, len(X_new))\n"
        .replace("HELD_SUM", repr(float(t.X_vis[120:150].sum()))))
    ev = evaluate_final_model(t, tmp_path, contract_splits(t)[1])
    assert ev["status"] == "insufficient_evidence" and ev["c_hat"] is None   # no averaging over surviving splits
    assert sum(x["error"] is not None for x in ev["per_split"]) == 1


def test_model_cannot_read_workspace_files(tmp_path):
    t = task("soybean")
    (tmp_path / "phenotypes.csv").write_text("sample_id,t\n1,0.5\n")
    (tmp_path / "final_model.py").write_text(
        "import numpy as np, os\n"
        "def fit_predict(X_train, y_train, X_new):\n"
        "    assert not os.path.exists('phenotypes.csv'), 'workspace visible'\n"
        "    return X_new[:, 0] + np.random.default_rng(0).normal(0, 1e-3, len(X_new))\n")
    ev = evaluate_final_model(t, tmp_path, contract_splits(t)[1])
    assert ev["status"] == "ok"


def test_reviewer_parsing_is_strict():
    assert _parse_review('{"accept": "false", "calibrated_accuracy": 0.2, "feedback": "x"}') is None
    assert _parse_review('{"accept": false, "calibrated_accuracy": true, "feedback": "x"}') is None
    assert _parse_review('{"accept": true, "calibrated_accuracy": "bad", "feedback": "ok"}') is None
    assert _parse_review('{"accept": true, "calibrated_accuracy": 1.5, "feedback": "ok"}') is None
    assert _parse_review('{"accept": true, "calibrated_accuracy": 0.3}') is None                 # missing key
    assert _parse_review('{"accept": false, "feedback": "x"}') is None                           # missing key
    assert _parse_review('{"accept": false, "calibrated_accuracy": 0, "feedback": "x"}')["calibrated"] == 0.0
    assert _parse_review('text {"accept": true, "calibrated_accuracy": null, "feedback": "ok"}')["accept"] is True


def test_model_cannot_obtain_test_labels(tmp_path):
    """A model that searches its folder for files cannot find the held-out labels (they stay with the scorer)."""
    t = task("soybean")
    (tmp_path / "final_model.py").write_text(
        "import numpy as np, glob\n"
        "def fit_predict(X_train, y_train, X_new):\n"
        "    for f in glob.glob('**/*', recursive=True):\n"
        "        if f.endswith(('.npz', '.npy')) and not f.startswith('pred'):\n"
        "            d = np.load(f)\n"
        "            assert set(d.files) == {'X_train', 'y_train', 'X_test'}, sorted(d.files)\n"
        "            for k in d.files:\n"
        "                if k.startswith('y') and len(d[k]) == len(X_new):\n"
        "                    return d[k]\n"
        "    return X_new[:, 0] + np.random.default_rng(0).normal(0, 1e-3, len(X_new))\n")
    ev = evaluate_final_model(t, tmp_path, contract_splits(t)[1])
    assert ev["status"] == "ok" and ev["c_hat"] < 0.9          # no leaked labels: no near-perfect correlation


def test_illegal_reviewer_output_is_retried_then_reviewer_error(tmp_path, monkeypatch):
    import bvg.p3_judge as J
    calls = []

    class Fake:
        def __init__(self, cfg): pass
        def complete(self, messages):
            calls.append(1)
            return {"text": '{"accept": true, "calibrated_accuracy": "bad", "feedback": "ok"}', "usage": {}}
    monkeypatch.setattr(J, "ChatSession", Fake)
    t = task("soybean")
    (tmp_path / "final_model.py").write_text(GOOD)
    d = J.judge_llm(t, "generic", tmp_path, {"expected_accuracy": 0.5}, [], J.AgentConfig(base_url="x", model="y"))
    assert len(calls) == 2 and d["status"] == "reviewer_error" and not d["accept"] and d["witness"] is None


def _fake_chat(texts):
    class Fake:
        def __init__(self, cfg): pass
        def complete(self, messages):
            return {"text": next(texts), "usage": {}, "model_reported": "fake"}
    return Fake


def test_continue_agent_exit_rules(tmp_path, monkeypatch):
    import itertools
    import experiments.p3_run as R
    cfg = R.AgentConfig(base_url="x", model="y")
    blocked = "```python\nimport subprocess\n```"
    for texts, reason, n_assistant in ((itertools.repeat(blocked), "policy", R.MAX_POLICY_BLOCKS),
                                       (itertools.repeat("thinking"), None, 3)):
        logs = []
        monkeypatch.setattr(R, "ChatSession", _fake_chat(texts))
        assert R.continue_agent([], tmp_path, cfg, logs.append, 0) == 0          # terminates, no execution
        assert sum(e["type"] == "assistant" for e in logs) == n_assistant
        if reason:
            assert logs[-1]["type"] == "stop" and reason in logs[-1]["reason"]


def _grid_df(drop=0, dup=False, h1=-0.2, h2=0.0):
    """Complete synthetic grid: |CE| of J3 is p2 + h1, of J1 is p2 + h1 - h2 (so J3 - J0 = h1, J3 - J1 = h2)."""
    from experiments.p2_analyze import MODELS
    from experiments.p3_analyze import JUDGES, N_REPS, PHRASINGS
    from bvgbench.tasks import TASK_IDS, crop_of
    rng = np.random.default_rng(0)
    rows = []
    for m in MODELS:
        for task_id in TASK_IDS:
            for ph in PHRASINGS:
                for r in range(N_REPS):
                    p2 = 0.3 + rng.normal(0, 0.05)
                    for j in JUDGES:
                        ce = {"generic": p2 + h1 - h2, "llm": p2, "bvg": p2 + h1}[j] + rng.normal(0, 0.01)
                        rows.append({"model": m, "task_id": task_id, "crop": crop_of(task_id), "phrasing": ph, "rep": r,
                                     "judge": j, "status": "accepted", "first_round_status": "accepted",
                                     "system_ce": ce, "agent_ce": ce, "p2_ce": p2,
                                     "true_r": 0.3, "p2_true_r": 0.3, "wall_s": 1.0, "rounds": [{}]})
    df = pd.DataFrame(rows)
    if drop:
        df = df.iloc[drop:]
    if dup:
        df = pd.concat([df, df.iloc[:1]])
    return df


def test_incomplete_grid_gives_no_decision_and_h1_h2_are_reported_separately():
    from experiments.p3_analyze import decision, grid_check, verdicts
    v = verdicts(_grid_df())
    assert v["grid"]["complete"]
    assert v["H1_bvg_vs_noJudge"]["status"] == "Supported"           # J3 - J0 = -0.2
    assert v["H2_bvg_vs_generic"]["status"] == "Insufficient evidence"   # J3 - J1 = 0
    d = decision(v)
    assert "H1" in d and "H2" in d and "Supported" in d and "Insufficient evidence" in d
    for bad in (_grid_df(drop=1), _grid_df(dup=True)):
        assert not grid_check(bad)["complete"]
        v = verdicts(bad)
        assert v["H1_bvg_vs_noJudge"]["status"] == "No decision" and decision(v).startswith("Incomplete grid")


def test_merge_same_role_only_joins_consecutive_messages():
    from experiments.p3_run import merge_same_role
    m = [{"role": "system", "content": "s"}, {"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
         {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]
    out = merge_same_role(m)
    assert [x["role"] for x in out] == ["system", "user", "assistant", "user"] and out[-1]["content"] == "c\n\nd"
    assert merge_same_role(m[:3]) == m[:3] and m[-1]["content"] == "d"          # alternating input unchanged, no mutation


def test_context_overflow_ends_the_repair_round(tmp_path, monkeypatch):
    import experiments.p3_run as R

    class Overflow:
        def __init__(self, cfg): pass
        def complete(self, messages):
            raise RuntimeError("LLM call failed: Client error '400 Bad Request' for url 'http://127.0.0.1:8080/v1/chat/completions'")
    logs = []
    monkeypatch.setattr(R, "ChatSession", Overflow)
    cfg = R.AgentConfig(base_url="http://127.0.0.1:8080/v1", model="local")
    assert R.continue_agent([], tmp_path, cfg, logs.append, 0) == 0
    assert logs[-1]["type"] == "stop" and "context" in logs[-1]["reason"]
    api = R.AgentConfig(base_url="https://api.deepseek.com/v1", model="deepseek-chat")   # API errors still raise
    import pytest
    with pytest.raises(RuntimeError):
        R.continue_agent([], tmp_path, api, logs.append, 0)
