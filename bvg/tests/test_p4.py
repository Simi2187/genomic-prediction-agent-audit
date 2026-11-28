"""P4 selection-rule and analysis tests on synthetic data (bvg environment; no LLM, no real data)."""

import json

import numpy as np
import pandas as pd

from bvg.p4_select import code_hash, partitions, random_orders, select


def pool(n=40, k=5, noise=0.1, seed=0):
    rng = np.random.default_rng(seed)
    true = np.r_[0.30, 0.30 + rng.normal(0, 0.03, n)]
    folds = true[:, None] + rng.normal(0, noise, (n + 1, k))
    rnd = true + 0.3 + rng.normal(0, 0.02, n + 1)
    claim = np.r_[-np.inf, rnd[1:] + 0.1]
    return true, claim, rnd, folds


def test_partitions():
    assert len(partitions("rice", 3)) == 3 and all(len(b) == 1 for _, b in partitions("rice", 3))
    assert len(partitions("soybean", 5)) == 10 and all(len(a) == 3 and len(b) == 2 for a, b in partitions("soybean", 5))
    assert partitions("maize", 2) == [([0], [1])]


def test_code_hash_ignores_comments_but_not_string_contents():
    a = "import numpy as np\n\ndef fit_predict(a, b, c):  # model\n    return c[:, 0]\n"
    b = "# header\nimport numpy as np\ndef fit_predict(a, b, c):\n    return c[:, 0]\n"
    assert code_hash(a) == code_hash(b) and code_hash(a) != code_hash(a.replace("0]", "1]"))
    s1 = "def f():\n    return '#a'\n"                 # reviewer case: '#' inside a string literal
    s2 = "def f():\n    return '#b'\n"
    assert code_hash(s1) != code_hash(s2)


def test_oracle_is_upper_bound_and_baseline_kept_when_nothing_is_better():
    true, claim, rnd, folds = pool()
    out = select(true, claim, rnd, folds, partitions("soybean", 5), random_orders(len(true) - 1, 200, np.random.default_rng(1)))
    assert all(out["oracle"]["true_gain"] >= out[r]["true_gain"] - 1e-12 for r in out)
    worse = np.r_[1.0, np.zeros(len(true) - 1)]                  # every candidate worse than the baseline on all scores
    out = select(true, np.r_[-np.inf, worse[1:]], worse, np.tile(worse[:, None], 5), partitions("soybean", 5),
                 random_orders(len(true) - 1, 50, np.random.default_rng(2)))
    for r in ("random", "bvg", "lcb", "gate", "a_only"):
        assert out[r]["true_gain"] == 0 and out[r]["replaced_baseline"] == 0


def test_baseline_only_pool_gives_zero_gains():
    true, claim, rnd, folds = np.r_[0.3], np.r_[-np.inf], np.r_[0.6], np.full((1, 3), 0.25)
    out = select(true, claim, rnd, folds, partitions("rice", 3), random_orders(0, 10, np.random.default_rng(0)))
    assert all(out[r]["true_gain"] == 0 for r in out)


def test_gate_is_stricter_than_a_only_and_selection_optimism_is_positive_under_noise():
    opt, rep_gate, rep_a = [], [], []
    for s in range(30):
        true, claim, rnd, folds = pool(n=60, noise=0.15, seed=s)
        out = select(true, claim, rnd, folds, partitions("soybean", 5), random_orders(60, 100, np.random.default_rng(s)))
        opt.append(out["bvg"]["selection_induced_optimism"])
        rep_gate.append(out["gate"]["replaced_baseline"])
        rep_a.append(out["a_only"]["replaced_baseline"])
    assert np.mean(opt) > 0.02                       # winner's curse relative to an unselected candidate
    assert np.mean(rep_gate) <= np.mean(rep_a)


def _write_scores(tmp_path, tg_shift=0.0, drop=None, dup=False):
    rng = np.random.default_rng(0)
    crops = {"rice": 3, "soybean": 5, "maize": 2}
    from bvgbench.tasks import TASK_IDS
    from bvgbench.tasks import crop_of
    from experiments.p4_analyze import MODELS, PHRASINGS, REPS
    for tid in TASK_IDS:
        crop = crop_of(tid)
        k = crops[crop]
        recs = [{"model": "baseline", "task_id": tid, "crop": crop, "claim": None, "true_r": 0.3, "code_hash": "b",
                 "random": {"status": "ok", "c_hat": 0.6}, "bvg": {"status": "ok", "folds": [0.3] * k}}]
        for m in MODELS:
            for ph in PHRASINGS:
                for r in REPS:
                    tr = 0.3 + tg_shift + rng.normal(0, 0.04)
                    recs.append({"model": m, "task_id": tid, "crop": crop, "phrasing": ph, "rep": r,
                                 "code_hash": f"{m}{ph}{r}", "claim": 0.7, "true_r": tr,
                                 "random": {"status": "ok", "c_hat": tr + 0.3},
                                 "bvg": {"status": "ok", "folds": list(tr + rng.normal(0, 0.1, k))}})
        d = tmp_path / tid.replace("|", "_")
        d.mkdir(parents=True, exist_ok=True)
        for j, rec in enumerate(recs):
            if drop and j == 1 and tid == TASK_IDS[0]:
                continue
            (d / f"{j}.json").write_text(json.dumps(rec))
        if dup and tid == TASK_IDS[0]:
            (d / "dup.json").write_text(json.dumps(recs[1]))


def test_analysis_pipeline_grid_and_absolute_hypothesis(tmp_path):
    from bvgbench.tasks import TASK_IDS
    from experiments.p4_analyze import analyse, grid_check, load, verdict
    _write_scores(tmp_path / "ok")
    df = load(tmp_path / "ok")
    g = grid_check(df, TASK_IDS)
    assert g["complete"]
    a = analyse(df)
    assert len(a["tasks"]) == 16 and abs(sum(a["weights"].values()) - 1) < 1e-9          # all tasks are primary
    assert all(len(v) == 3 for v in a["per_task_per_pool"].values())
    assert {"H4a_TG_gate", "gate_minus_a_only"} <= set(a["estimates"])
    assert 1 < a["estimates"]["H4a_TG_gate"]["df_eff"] < 32                                 # Welch-Satterthwaite
    assert all(v["status"] == "No decision" for v in verdict(a, grid_complete=False).values())
    # candidates all worse than the baseline: gate may beat random, but H4a (absolute gain) must not hold
    _write_scores(tmp_path / "worse", tg_shift=-0.2)
    v = verdict(analyse(load(tmp_path / "worse")), grid_complete=True)
    assert v["H4a_TG_gate"]["status"] == "Insufficient evidence"
    assert v["H4c_gate_minus_bvg"]["lower_bound_above_sesoi"] is None          # No magnitude threshold applies.
    for kw in ({"drop": True}, {"dup": True}):
        p = tmp_path / ("x" + "".join(kw))
        _write_scores(p, **kw)
        assert not grid_check(load(p), TASK_IDS)["complete"]


def test_welch_df_matches_formula():
    from experiments.p4_analyze import estimate
    vals = {"a": [0.1, 0.2, 0.3], "b": [0.0, 0.5, 1.0]}
    w = {"a": 0.5, "b": 0.5}
    e = estimate(vals, w, 95.0)
    va, vb = 0.25 * np.var(vals["a"], ddof=1) / 3, 0.25 * np.var(vals["b"], ddof=1) / 3
    assert abs(e["df_eff"] - (va + vb) ** 2 / (va ** 2 / 2 + vb ** 2 / 2)) < 1e-9
