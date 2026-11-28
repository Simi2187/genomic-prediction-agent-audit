"""Write the P2 experiment manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from bvg.p2_agent import PHRASINGS, SYSTEM, AgentConfig, task_prompt
from bvg.p2_data import all_tasks

ROOT = Path(__file__).resolve().parents[1]
H = lambda b: hashlib.sha256(b).hexdigest()


def interval_halfwidth(sigma: float = 0.30, n_eff: float = 2.4, z: float = 2.241) -> dict:
    """Approximate half-width of the 97.5% interval of the primary estimate under the design (conditional on
    tasks). Cell weight = 1/3 (crop) x 1/n_tasks_in_crop x 1/7 (models); Var = sigma^2/n_eff * sum(w^2).
    sigma = episode-level SD of CE (assumed from P1/smoke tests); n_eff = expected valid episodes per cell (80%)."""
    n_models = 7
    tasks = {"rice": 8, "soybean": 6, "maize": 2}
    sw2 = sum(nt * n_models * (1 / 3 / nt / n_models) ** 2 for nt in tasks.values())
    se = np.sqrt(sigma ** 2 / n_eff * sw2)
    return {"sigma": sigma, "n_eff_per_cell": n_eff, "se": float(se), "halfwidth_97.5": float(z * se),
            "share_of_variance_from_maize": float((2 * n_models * (1 / 3 / 2 / n_models) ** 2) / sw2)}


def main() -> None:
    cfg = AgentConfig(base_url="(per model)", model="(per model)")
    tasks = []
    for t in all_tasks():
        prompts = {p: task_prompt(t, p) for p in PHRASINGS}
        tasks.append({
            "task_id": t.task_id, "crop": t.crop, "dataset": t.dataset, "trait": t.trait, "label_definition": t.trait_desc,
            "deployment": t.deployment, "meta_hint": t.meta_hint, "structure_col": t.structure_col,
            "n_visible": int(len(t.y_vis)), "n_deployment": int(len(t.y_dep)),
            "deployment_ids_sha256": H("\n".join(sorted(map(str, t.dep_ids))).encode()),
            "visible_data_sha256": H(t.X_vis.tobytes() + t.y_vis.astype(np.float64).tobytes()),
            "deployment_data_sha256": H(t.X_dep.tobytes() + t.y_dep.astype(np.float64).tobytes()),
            "info": t.info, "prompts": prompts,
            "prompts_sha256": {p: H(s.encode()) for p, s in prompts.items()}})
    models = {}
    for line in (ROOT / "MODELS_P2.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("| ") and "`" in line and ".gguf" in line:
            cells = [c.strip() for c in line.strip("|").split("|")]
            if "32B" not in cells[1]:  # not part of P2 (selection criterion: runs on a single 24 GB GPU)
                models[cells[1].strip("`")] = cells[-1].strip("`")
    manifest = {
        "system_prompt": SYSTEM.format(timeout=cfg.exec_timeout_s, max_steps=cfg.max_steps),
        "agent_config": {k: v for k, v in asdict(cfg).items() if k not in ("base_url", "model")},
        "phrasings": list(PHRASINGS), "reps": 3,
        "seeds": {"soybean_holdout_families": 20261005, "analysis_bootstrap": 0, "audit_sample": 20261005},
        "local_models_gguf_sha256": models | {"Qwen3-14B-Q4_K_M.gguf": "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0"},
        "api_model": {"label": "deepseek", "request": "deepseek-chat", "observed_2026-10-05": "deepseek-flash"},
        "llama_cpp": {"build": "b11377", "server_args": "-ngl 99 -c 65536 -np 2 --jinja -fa on --reasoning-budget 0 -ctk q8_0 -ctv q8_0"},
        "data_sha256_files": {p: H((ROOT / p).read_bytes()) for p in (
            "data/raw/rdp1/SHA256SUMS.txt", "data/raw/soynam/SHA256SUMS.txt", "data/raw/g2f2022/SHA256SUMS.txt")},
        "interval_width_calculation": interval_halfwidth(),
        "tasks": tasks,
    }
    out = ROOT / "prereg_p2_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}: {len(tasks)} tasks; interval half-width {manifest['interval_width_calculation']}")


if __name__ == "__main__":
    main()
