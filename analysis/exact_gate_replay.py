"""Compute the order-averaged P4 gate contrasts from archived fold scores.
"""
from collections import defaultdict
from functools import cache
from itertools import combinations
from statistics import mean

import numpy as np

from reproduce import DEST, RESULTS, all_folds_valid, deduplicate, read_json, score, write_table


def expected_deployment(group_a, group_b, deployment):
    """Entry zero is ridge. Strict improvement yields an acyclic set of transitions."""
    @cache
    def expectation(i):
        successors = [j for j in range(1, len(deployment))
                      if group_a[j] > group_a[i] and group_b[j] > group_b[i]]
        if not successors:
            return deployment[i]
        # The first eligible arrival is uniform. All later eligible candidates
        # lie in this same set and retain a uniformly random relative order.
        return mean(expectation(j) for j in successors)

    return expectation(0)


def top_deployment(records, rule):
    best = max(r[rule]["c_hat"] for r in records)
    # All tied maxima have the same deployment value in these pools, so the
    # result is independent of the tie-breaking order.
    outcomes = {r["true_r"] for r in records if r[rule]["c_hat"] == best}
    assert len(outcomes) == 1
    return outcomes.pop()


def pool_contrasts(challengers, ridge):
    records = [ridge, *challengers]
    folds = ridge["bvg"]["fold_names"]
    assert all(r["bvg"]["fold_names"] == folds for r in records)
    crop = ridge["crop"]
    n = {"rice": 3, "soybean": 5, "maize": 2}[crop]
    assert len(folds) == n
    if crop == "maize":
        years = [int(name.removeprefix("first tested in ")) for name in folds]
        assert years[0] > years[1]
        partitions = [(1,)]
    else:
        partitions = list(combinations(range(n), 2 if crop == "soybean" else 1))
    values = np.array([r["bvg"]["folds"] for r in records], dtype=float)
    deployment = [r["true_r"] for r in records]
    selected = []
    for group_b in partitions:
        group_a = [i for i in range(n) if i not in group_b]
        selected.append(expected_deployment(values[:, group_a].mean(axis=1),
                                            values[:, list(group_b)].mean(axis=1), deployment))
    gate = mean(selected)
    return dict(gate_minus_ridge=gate-ridge["true_r"], gate_minus_random=gate-top_deployment(records, "random"),
                gate_minus_matched=gate-top_deployment(records, "bvg"))


def main():
    score_dir = RESULTS / "p4/scores"
    baselines = {}
    for path in sorted((score_dir / "_baseline").glob("*.json")):
        ridge = read_json(path)
        assert all_folds_valid(ridge) and score(ridge["true_r"]) is not None
        baselines[ridge["task_id"]] = ridge
    pools = defaultdict(list)
    for path in sorted(score_dir.glob("*/*/*/*.json")):
        r = read_json(path)
        pools[r["task_id"], r["rep"]].append(r)
    assert len(baselines) == 16 and len(pools) == 48
    results = []
    for (task, rep), pool in sorted(pools.items()):
        assert len(pool) == 21
        challengers = deduplicate([r for r in pool if all_folds_valid(r) and score(r["true_r"]) is not None])
        ridge = baselines[task]
        results.append(dict(crop=ridge["crop"], task=task, replicate=rep, challengers=len(challengers),
                            **pool_contrasts(challengers, ridge)))
    assert sum(row["challengers"] for row in results) == 712

    # Read the original Monte Carlo results only after calculating the exact contrasts.
    original = read_json(next((RESULTS / "p4/analysis").glob("*/p4.json")))["primary"]
    primary = {"gate_minus_ridge": "H4a_TG_gate", "gate_minus_random": "H4b_gate_minus_random",
               "gate_minus_matched": "H4c_gate_minus_bvg"}
    comparisons = []
    for contrast, archived_name in primary.items():
        crop_tasks = defaultdict(lambda: defaultdict(list))
        for row in results:
            crop_tasks[row["crop"]][row["task"]].append(row[contrast])
            archived_pool = original["per_task_per_pool"][row["task"]][row["replicate"]]
            row["sampled_" + contrast] = archived_pool[archived_name]
        assert all(len(values) == 3 for tasks in crop_tasks.values() for values in tasks.values())
        exact = mean(mean(mean(values) for values in tasks.values()) for tasks in crop_tasks.values())
        sampled = original["estimates"][archived_name]["estimate"]
        comparisons.append(dict(contrast=contrast, pools=len(results), exact_order_mean=exact,
                                sampled_order_mean=sampled, exact_minus_sampled=exact-sampled))
    DEST.mkdir(parents=True, exist_ok=True)
    write_table("p4_exact_gate_by_pool.csv", results)
    write_table("p4_exact_gate_contrasts.csv", comparisons)


if __name__ == "__main__":
    main()
