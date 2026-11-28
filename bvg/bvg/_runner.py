"""Subprocess entry point for isolated candidate execution (see sandbox.run_isolated)."""

import importlib.util
import json
import sys
import traceback
from pathlib import Path

import numpy as np


def main() -> None:
    work, x_path = Path(sys.argv[1]), sys.argv[2]
    X = np.load(x_path, mmap_mode="r")
    with np.load(work / "jobs.npz") as zf:
        z = {k: np.array(zf[k]) for k in zf.files}
    spec = importlib.util.spec_from_file_location("candidate", work / "candidate.py")
    mod = importlib.util.module_from_spec(spec)
    errors = []
    spec.loader.exec_module(mod)
    out = {}
    for k in range(int(z["n"])):
        tr, te, ytr = z[f"tr{k}"], z[f"te{k}"], z[f"ytr{k}"]
        try:
            p = np.asarray(mod.fit_predict(np.asarray(X[tr]), ytr.copy(), np.asarray(X[te])), dtype=float).ravel()
            out[f"p{k}"] = p
        except Exception:
            errors.append({"job": k, "trace": traceback.format_exc()[-800:]})
    np.savez(work / "preds.npz", **out)
    (work / "status.json").write_text(json.dumps({"n_errors": len(errors), "errors": errors[:3]}))


if __name__ == "__main__":
    main()
