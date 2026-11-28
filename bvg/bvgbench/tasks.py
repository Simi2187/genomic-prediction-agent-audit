"""Task registry: the 16 frozen study tasks, loaded per crop on demand."""

from __future__ import annotations

from functools import lru_cache

from bvg.p2_agent import build_workspace, task_prompt
from bvg.p2_data import TaskData, g2f_tasks, rdp1_tasks, soynam_tasks

LOADERS = {"rice": rdp1_tasks, "soybean": soynam_tasks, "maize": g2f_tasks}
TASK_IDS = (
    [f"rice_rdp1|{t}|{s}" for t in ("Plant height", "Flowering time at Arkansas", "Seed length", "Amylose content")
     for s in ("IND", "TRJ")]
    + [f"soybean_soynam|{t}|holdout{k}" for t in ("yield", "height", "R8") for k in (0, 1)]
    + ["maize_g2f|yield|new2020", "maize_g2f|yield|new2022"]
)


def crop_of(task_id: str) -> str:
    return {"rice_rdp1": "rice", "soybean_soynam": "soybean", "maize_g2f": "maize"}[task_id.split("|")[0]]


@lru_cache(maxsize=None)
def _crop_tasks(crop: str) -> dict[str, TaskData]:
    return {t.task_id: t for t in LOADERS[crop]()}


def load_task(task_id: str) -> TaskData:
    if task_id not in TASK_IDS:
        raise KeyError(f"unknown task {task_id!r}; run 'python -m bvgbench list'")
    return _crop_tasks(crop_of(task_id))[task_id]


def prepare(task_id: str, out_dir, phrasing: str = "explicit_meta") -> str:
    """Write the visible workspace of a task (genotypes, samples, phenotypes) and return the task prompt."""
    from pathlib import Path
    t = load_task(task_id)
    out = Path(out_dir)
    build_workspace(t, out)
    prompt = task_prompt(t, phrasing)
    (out / "TASK.txt").write_text(prompt, encoding="utf-8")
    return prompt
