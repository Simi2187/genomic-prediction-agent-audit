"""Fast tests on synthetic data (no download, no LLM)."""

from pathlib import Path

import numpy as np

from bvg.evolve import FORBIDDEN, Evolver
from bvg.protocol import make_scenario, split_jobs
from bvg.sandbox import run_isolated
from bvg.splits import kinship_cluster_splits, max_cross_kinship, random_splits, vanraden_grm

SEED = (Path(__file__).resolve().parents[1] / "candidates" / "library" / "ridge_rrblup.py").read_text()


def synthetic(n=160, m=400, seed=0):
    """Three subpopulations with distinct allele frequencies and families inside each."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(["A", "B", "C"], n // 3 + 1)[:n]
    X = np.zeros((n, m), dtype=np.float32)
    for g in "ABC":
        idx = np.where(groups == g)[0]
        p = rng.uniform(0.05, 0.95, m)
        founders = (rng.random((8, m)) < p).astype(np.float32) * 2
        for i in idx:
            f = founders[rng.integers(8)]
            flip = rng.random(m) < 0.05
            X[i] = np.where(flip, 2 - f, f)
    beta = rng.normal(0, 1, m) * (rng.random(m) < 0.05)
    y = X @ beta + rng.normal(0, 1, n)
    return X, groups, y


def test_splits_disjoint_and_kinship_reduced():
    X, groups, _ = synthetic()
    G = vanraden_grm(X)
    d = np.diag(G)
    K = G / np.sqrt(np.outer(d, d))
    kin = kinship_cluster_splits(G, 4, seed=1)
    rnd = random_splits(len(X), 4, 0.25, seed=1)
    for s in kin + rnd:
        assert np.intersect1d(s.train, s.test).size == 0
        assert len(s.train) + len(s.test) == len(X)
    assert np.mean([max_cross_kinship(K, s.train, s.test) for s in kin]) < \
        np.mean([max_cross_kinship(K, s.train, s.test) for s in rnd])


def test_isolated_run_never_writes_test_phenotypes(tmp_path):
    X, groups, y = synthetic()
    sc = make_scenario(X, groups, y, "t", "C", seed=0, n_kin_folds=3)
    x_path = tmp_path / "X.npy"
    np.save(x_path, X)
    spy = SEED + (
        "\n_orig = fit_predict\n"
        "def fit_predict(X_train, y_train, X_test):\n"
        "    assert len(y_train) == len(X_train)\n"
        "    return _orig(X_train, y_train, X_test)\n")
    run = run_isolated(spy, x_path, sc.y, split_jobs(sc), timeout_s=120)
    assert run["status"] == "ok"
    assert all(p is not None for p in run["preds"])


def test_policy_screen():
    assert FORBIDDEN.search("import os\n")
    assert FORBIDDEN.search("d = np.load('x.npz')")
    assert FORBIDDEN.search("with open('f') as fh: pass")
    assert not FORBIDDEN.search(SEED)
    assert not FORBIDDEN.search("z = np.cos(pos)")


class StubLLM:
    """Test double only: returns the seed program with a different ridge grid."""

    def chat(self, system, user):
        code = SEED.replace("np.logspace(1, 6, 21)", "np.logspace(0, 5, 11)")
        return {"text": f"Rationale.\n```python\n{code}```", "usage": {}, "latency_s": 0.0}


def test_evolver_end_to_end(tmp_path):
    X, groups, y = synthetic()
    x_path = tmp_path / "X.npy"
    np.save(x_path, X)
    scs = [make_scenario(X, groups, y, "t", "C", seed=0, n_kin_folds=3)]
    for cond in ("S1", "S1G", "BVG", "BVGR"):
        out = tmp_path / cond
        out.mkdir()
        ev = Evolver(scs, x_path, cond, StubLLM(), out, timeout_s=120, n_parallel=1, m=X.shape[1])
        ev.seed(SEED)
        ev.run(2)
        lines = (out / "candidates.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 3
        assert ev.archive[0].scores["truth"] is not None


def test_gate_rejects_noise_and_accepts_consistent_gain():
    from bvg.selection import decide
    rng = np.random.default_rng(0)
    assert not decide(rng.normal(0.0, 0.05, 20), "gated")["accept"]
    assert decide(rng.normal(0.05, 0.01, 20), "gated")["accept"]
    assert decide(np.array([0.01, -0.005, 0.002]), "raw")["accept"]


def test_candidate_runtime_error_is_flagged(tmp_path):
    X, groups, y = synthetic()
    x_path = tmp_path / "X.npy"
    np.save(x_path, X)
    scs = [make_scenario(X, groups, y, "t", "C", seed=0, n_kin_folds=3)]
    ev = Evolver(scs, x_path, "S1", StubLLM(), tmp_path, timeout_s=120, n_parallel=1, m=X.shape[1])
    from bvg.evolve import Candidate
    bad = "def fit_predict(X_train, y_train, X_test):\n    raise TypeError('bad argument solver')\n"
    c = ev.evaluate(Candidate(1, None, bad))
    assert c.status == "candidate_error"
    assert "solver" in c.error


def test_undecodable_child_stderr_does_not_crash(tmp_path):
    X, groups, y = synthetic()
    sc = make_scenario(X, groups, y, "t", "C", seed=0, n_kin_folds=3)
    x_path = tmp_path / "X.npy"
    np.save(x_path, X)
    noisy = SEED + "\nimport os as _o\n_o.write(2, bytes([0x80, 0xff, 10]))\n"
    run = run_isolated(noisy, x_path, sc.y, split_jobs(sc), timeout_s=120)
    assert run["status"] == "ok"
    assert isinstance(run["stderr"], str)
