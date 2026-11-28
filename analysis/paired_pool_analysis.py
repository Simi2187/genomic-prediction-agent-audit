"""Compare score error and rank agreement on identical P4 candidate sets.
"""
from argparse import ArgumentParser
from collections import defaultdict
import csv
from math import isfinite
from pathlib import Path
from statistics import mean
from scipy.stats import spearmanr


def load_pools(path):
    required = {"crop", "task", "replicate", "candidate_id", "random_score",
                "matched_score", "deployment_score"}
    pools = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or ())
        if missing:
            raise ValueError("Missing columns: " + ", ".join(sorted(missing)))
        for line, row in enumerate(reader, start=2):
            crop, task, replicate, candidate = (
                row[key].strip() for key in ("crop", "task", "replicate", "candidate_id")
            )
            crop = crop.lower()
            if not all((crop, task, replicate, candidate)):
                raise ValueError(f"Missing identifier on line {line}")
            pool = pools[crop, task, replicate]
            if candidate in pool:
                raise ValueError(f"Duplicate candidate on line {line}: {candidate}")
            scores = tuple(float(row[key]) for key in
                           ("random_score", "matched_score", "deployment_score"))
            if not all(isfinite(x) and abs(x) <= 1 for x in scores):
                raise ValueError(f"Invalid correlation on line {line}")
            pool[candidate] = scores
    shapes = defaultdict(lambda: defaultdict(set))
    for (crop, task, replicate), candidates in pools.items():
        shapes[crop][task].add(replicate)
        if not 11 <= len(candidates) <= 18:
            raise ValueError(f"Unexpected pool size for {crop}, {task}, {replicate}")
    if {crop: len(tasks) for crop, tasks in shapes.items()} != {"rice": 8, "soybean": 6, "maize": 2}:
        raise ValueError("Expected 8 rice, 6 soybean and 2 maize tasks")
    if any(len(replicates) != 3 for tasks in shapes.values() for replicates in tasks.values()):
        raise ValueError("Expected three distinct replicates per task")
    if sum(map(len, pools.values())) != 712:
        raise ValueError("Expected the 712 eligible, within-pool deduplicated agent candidates, excluding ridge")
    return pools


def measure_pool(key, candidates):
    crop, task, replicate = key
    random, matched, deployment = zip(*candidates.values())
    if any(len(set(scores)) < 2 for scores in (random, matched, deployment)):
        raise ValueError(f"Undefined rank correlation for {key}: a score is constant")
    random_mae = mean(abs(s - d) for s, d in zip(random, deployment))
    matched_mae = mean(abs(s - d) for s, d in zip(matched, deployment))
    random_rho = float(spearmanr(random, deployment).statistic)
    matched_rho = float(spearmanr(matched, deployment).statistic)
    return dict(crop=crop, task=task, replicate=replicate, candidates=len(candidates),
                random_mae=random_mae, matched_mae=matched_mae, delta_mae=matched_mae-random_mae,
                random_rho=random_rho, matched_rho=matched_rho, delta_rho=matched_rho-random_rho,
                lower_error_and_lower_rank=int(matched_mae < random_mae and matched_rho < random_rho))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    pools = load_pools(args.candidates)
    rows = [measure_pool(key, candidates) for key, candidates in sorted(pools.items())]
    summaries = []
    for crop in ("rice", "soybean", "maize"):
        selected = [row for row in rows if row["crop"] == crop]
        summaries.append(dict(scope=crop, pools=len(selected),
                              lower_error_and_lower_rank=sum(r["lower_error_and_lower_rank"] for r in selected),
                              mean_delta_mae=mean(r["delta_mae"] for r in selected),
                              mean_delta_rho=mean(r["delta_rho"] for r in selected)))
    overall = dict(scope="overall", pools=len(rows),
                   lower_error_and_lower_rank=sum(r["lower_error_and_lower_rank"] for r in rows),
                   mean_delta_mae=mean(s["mean_delta_mae"] for s in summaries),
                   mean_delta_rho=mean(s["mean_delta_rho"] for s in summaries))
    args.output_directory.mkdir(exist_ok=True, parents=True)
    write_csv(args.output_directory / "per_pool.csv", rows)
    write_csv(args.output_directory / "summary.csv", summaries + [overall])


if __name__ == "__main__":
    main()
