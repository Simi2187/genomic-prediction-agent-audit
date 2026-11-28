"""Recompute the two prespecified P3 contrasts from the paired run records."""
import csv
import json
from collections import defaultdict
from math import isclose, sqrt
from pathlib import Path
from statistics import mean, variance
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bvg" / "results"
PROMPTS = ("generic", "explicit_meta")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def episode(row):
    return row["model"], row["task_id"], row["phrasing"], row["rep"]


def estimate_prompt(cells):
    # cells contain paired differences from valid repetitions only
    variances = [(len(xs)-1, variance(xs)) for xs in cells.values() if len(xs) > 1]
    pooled = sum(df * val for df, val in variances) / sum(df for df, val in variances)
    tasks = defaultdict(set)
    configs = defaultdict(set)
    for crop, task, model in cells:
        tasks[crop].add(task)
        configs[crop, task].add(model)

    estimate, sampling_variance = 0, 0
    for (crop, task, _), xs in cells.items():
        weight = 1 / (len(tasks) * len(tasks[crop]) * len(configs[crop, task]))
        estimate += weight * mean(xs)
        sampling_variance += weight ** 2 * (variance(xs) if len(xs) > 1 else pooled) / len(xs)
    return estimate, sampling_variance


def compare(records, branch, archived):
    differences = {name: defaultdict(list) for name in PROMPTS}
    n = lower = equal = 0
    for item in records.values():
        j3 = item["bvg"]
        if branch == "J0":
            other = j3["p2_ce"]
        else:
            other = item["generic"]["system_ce"]
        if j3["system_ce"] == "" or other == "":
            continue
        delta = abs(float(j3["system_ce"])) - abs(float(other))
        cell = j3["crop"], j3["task_id"], j3["model"]
        differences[j3["phrasing"]][cell].append(delta)
        n += 1
        lower += int(delta < 0)
        equal += int(delta == 0)
    means, variances = zip(*(estimate_prompt(differences[p]) for p in PROMPTS))
    point = mean(means)
    se = sqrt(sum(variances)) / len(PROMPTS)
    # The primary calculation used 2.2414 as its normal critical value.
    critical = round(norm.ppf(0.9875), 4)
    interval = (point - critical * se, point + critical * se)
    if not isclose(point, archived["estimate"], abs_tol=1e-12) or not isclose(se, archived["se"], abs_tol=1e-12):
        raise ValueError(f"Disagreement with archived P3 J3 versus {branch} estimate or SE")
    if any(abs(x-y) > 5e-7 for x, y in zip(interval, archived["ci"])):
        raise ValueError(f"Disagreement with archived P3 J3 versus {branch} interval")
    return dict(contrast=f"J3_minus_{branch}", paired_runs=n, estimate=point, se=se,
                ci97_5_low=interval[0], ci97_5_high=interval[1],
                j3_lower_absolute_error=lower, equal_absolute_error=equal, j3_higher_absolute_error=n-lower-equal)


def main():
    p3 = next((RESULTS / "p3" / "analysis").glob("*/runs.csv"))
    records = defaultdict(dict)
    for r in read_csv(p3):
        if r["judge"] in records[episode(r)]:
            raise ValueError("Duplicate P3 branch")
        records[episode(r)][r["judge"]] = r
    if len(records) != 672 or any(set(v) != {"bvg", "generic", "llm"} for v in records.values()):
        raise ValueError("Incomplete P3 design")
    verdict = json.loads(p3.with_name("verdict.json").read_text(encoding="utf-8-sig"))["verdicts"]
    contrasts = [compare(records, "J0", verdict["H1_bvg_vs_noJudge"]),
                 compare(records, "J1", verdict["H2_bvg_vs_generic"])]
    path = ROOT / "derived" / "primary_review_contrasts.csv"
    path.parent.mkdir(exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=contrasts[0])
        writer.writeheader()
        writer.writerows(contrasts)


if __name__ == "__main__":
    main()
