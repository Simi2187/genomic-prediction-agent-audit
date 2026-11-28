"""Calculate signed reporting-error components for each P2 primary prompt."""
import argparse
import csv
from collections import defaultdict
from math import fsum, isclose, isfinite
from pathlib import Path
from statistics import fmean

CROP_TASKS = {"rice": 8, "soybean": 6, "maize": 2}
PROMPTS = ("generic", "explicit_with_metadata")
IDS = ("prompt", "crop", "task", "generator", "replicate")
SCORES = ("claim", "random_score", "deployment_score")
COMPONENTS = ("claim_minus_random", "random_minus_deployment", "claim_minus_deployment")


def parse_score(value, line):
    value = value.strip()
    if value.lower() in {"", "nan", "na", "null", "none"}:
        return None
    number = float(value)
    if not isfinite(number) or abs(number) > 1:
        raise ValueError(f"Invalid correlation on line {line}: {value}")
    return number


def load_episodes(path):
    episodes = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(IDS + SCORES).difference(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            key = tuple(row[name].strip() for name in IDS)
            prompt, crop, _, _, _ = key
            if not all(key) or prompt not in PROMPTS or crop not in CROP_TASKS:
                raise ValueError(f"Invalid episode identifiers on line {line}: {key}")
            if key in episodes:
                raise ValueError(f"Duplicate initial episode on line {line}: {key}")
            episodes[key] = tuple(parse_score(row[name], line) for name in SCORES)
    return episodes


def average(vectors):
    return tuple(fmean(column) for column in zip(*vectors))


def summarise(episodes, prompt):
    cells = defaultdict(list)
    all_keys = [key for key in episodes if key[0] == prompt]
    counts = defaultdict(int)
    for key in all_keys:
        _, crop, task, generator, _ = key
        cell = (crop, task, generator)
        counts[cell] += 1
        claim, random_score, deployment = episodes[key]
        if None not in (claim, random_score, deployment):
            cells[cell].append((claim - random_score, random_score - deployment,
                                claim - deployment))

    # Validate the planned input before reweighting incomplete cells.
    tasks_by_crop = {crop: {task for c, task, _ in counts if c == crop} for crop in CROP_TASKS}
    generators = {generator for _, _, generator in counts}
    if (len(generators) != 7 or len(counts) != 112
            or any(n != 3 for n in counts.values())
            or any(len(tasks_by_crop[c]) != n for c, n in CROP_TASKS.items())):
        raise ValueError(f"{prompt}: supply all 336 planned episodes; leave unavailable scores blank")

    task_scores = defaultdict(list)
    for (crop, task, _), triples in cells.items():
        task_scores[crop, task].append(average(triples))
    row = dict(prompt=prompt, planned_runs=len(all_keys),
               complete_triples=sum(len(v) for v in cells.values()),
               represented_tasks=len(task_scores), empty_generator_task_cells=112 - len(cells))
    if len(task_scores) < 16:
        row.update(dict.fromkeys(COMPONENTS, None))
        row["status"] = "At least one task lacks a complete triple; full-design mean unavailable"
        return row

    crop_scores = defaultdict(list)
    for (crop, _), generator_means in task_scores.items():
        crop_scores[crop].append(average(generator_means))
    means = average([average(tasks) for tasks in crop_scores.values()])
    if not isclose(fsum(means[:2]), means[2], rel_tol=1e-12, abs_tol=1e-12):
        raise ArithmeticError("The weighted components do not reconstruct signed error")
    row.update(zip(COMPONENTS, means))
    row["status"] = "Descriptive complete-triple estimate"
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    episodes = load_episodes(args.input_csv)
    rows = [summarise(episodes, prompt) for prompt in PROMPTS]
    if args.input_csv.resolve() == args.output_csv.resolve():
        parser.error("Use a different path for output")
    with args.output_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
