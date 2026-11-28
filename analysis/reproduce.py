"""Reconstruct the signed-error and fixed-pool analyses from P2–P4 records."""
import csv
import json
from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, variance

from scipy.stats import t

import decompose_initial_reporting_error as signed
import paired_pool_analysis as pools

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "bvg" / "results"
DEST = ROOT / "derived"
MEASURES = ("random_mae", "matched_mae", "delta_mae", "random_rho", "matched_rho", "delta_rho")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_table(filename, rows):
    path = DEST / filename
    pools.write_csv(path, rows)
    return path


def index(rows):
    mapped = {}
    for row in rows:
        key = (row["model"], row["task_id"], row["phrasing"], str(row["rep"]).removeprefix("rep"))
        if key in mapped:
            raise ValueError(f"Duplicate episode identifier {key}")
        mapped[key] = row
    return mapped


def score(value):
    if value is None or value == "":
        return None
    number = float(value)
    return number if isfinite(number) and abs(number) <= 1 else None


def close(a, b):
    if a is None or b is None:
        return a is b
    return isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def validation_labels(episodes):
    """Count archived automatic labels across all runs, including invalid claims."""
    behaviour = read_json(next((RESULTS / "p2/analysis").glob("*/verdict.json")))["behaviour"]
    rows = []
    for prompt in ("generic", "explicit", "explicit_meta"):
        counts = Counter(r["eval_label"] for r in episodes.values() if r["phrasing"] == prompt)
        planned = counts.total()
        identifiable = counts["random"] + counts["group"]
        assert planned == 336 and counts == behaviour[prompt]["label_counts"]
        identifiable_share = counts["random"] / identifiable
        planned_share = counts["random"] / planned
        assert close(identifiable_share, behaviour[prompt]["random_share_of_identifiable"][0])
        assert close(planned_share, behaviour[prompt]["random_share_of_all_planned"])
        rows.append(dict(prompt=prompt, planned=planned, random=counts["random"], grouped=counts["group"],
                         none=counts["none"], unclear=counts["unclear"], identifiable=identifiable,
                         random_share_of_identifiable=identifiable_share, random_share_of_planned=planned_share))
    write_table("p2_validation_labels.csv", rows)


def signed_error(episodes):
    first_round = index(read_csv(RESULTS / "bioinformatics_supplement/p3_first_round_pairs.csv"))
    prompts = {"generic": "generic", "explicit_meta": "explicit_with_metadata"}
    planned = {key for key in episodes if key[2] in prompts}
    assert len(planned) == 672 and set(first_round) == planned
    prepared = []
    for key in sorted(planned):
        episode, review = episodes[key], first_round[key]
        model, task, prompt, rep = key
        claim, deployment = score(episode["claimed_r"]), score(episode["true_r"])
        random_score = score(review["random_score"])
        assert close(deployment, score(review["p2_true_r"])) and episode["crop"] == review["crop"]
        assert (review["random_status"] == "ok") == (random_score is not None)
        assert (episode["valid"] == "True") == (claim is not None and deployment is not None)
        prepared.append(dict(prompt=prompts[prompt], crop=episode["crop"], task=task,
                             generator=model, replicate=rep, claim=claim,
                             random_score=random_score, deployment_score=deployment))
    path = write_table("initial_episodes.csv", prepared)
    inputs = signed.load_episodes(path)
    write_table("signed_error_by_prompt.csv", [signed.summarise(inputs, p) for p in signed.PROMPTS])


def valid_score(record, method):
    assessment = record[method]
    if assessment["status"] != "ok":
        return False
    values = [score(x) for x in assessment["folds"]]
    if not values or None in values:
        return False
    assert close(mean(values), score(assessment["c_hat"]))
    return True


def all_folds_valid(record):
    return valid_score(record, "random") and valid_score(record, "bvg")


def read_pools(episodes):
    directory = RESULTS / "p4/scores"
    baselines = {}
    for path in sorted((directory / "_baseline").glob("*.json")):
        record = read_json(path)
        baselines[record["task_id"]] = record
    assert len(baselines) == 16
    assert all(r["claim"] is None and all_folds_valid(r) for r in baselines.values())
    records = index(read_json(p) for p in sorted(directory.glob("*/*/*/*.json")))
    assert len(records) == 1008 and records.keys() == episodes.keys()
    by_pool = defaultdict(list)
    for key, record in records.items():
        assert close(score(record["true_r"]), score(episodes[key]["true_r"]))
        assert close(score(record["claim"]), score(episodes[key]["claimed_r"]))
        by_pool[record["task_id"], record["rep"]].append(record)
    assert len(by_pool) == 48 and all(len(records) == 21 for records in by_pool.values())
    return baselines, by_pool


def deduplicate(eligible):
    by_hash = {}
    for record in sorted(eligible, key=lambda r: (r["model"], r["phrasing"])):
        assert record["code_hash"]
        by_hash.setdefault(record["code_hash"], record)
    return list(by_hash.values())


def highest_scoring_ids(challengers, ridge, method):
    candidates = [ridge, *challengers]
    best = max(r[method]["c_hat"] for r in candidates)
    return sorted((r["model"], r.get("phrasing", ""), r["code_hash"])
                  for r in candidates if r[method]["c_hat"] == best)


def rule_specific_screen(records, common, ridge, method):
    # This screen never consults deployment or the competing validation method.
    available = deduplicate([r for r in records if valid_score(r, method)])
    common_top = highest_scoring_ids(common, ridge, method)
    available_top = highest_scoring_ids(available, ridge, method)
    return dict(rule=method, common_challengers=len(common), rule_only_challengers=len(available),
                common_top_ids=json.dumps(common_top), rule_only_top_ids=json.dumps(available_top),
                same_top_set=common_top == available_top)


def gate_screen_additions(records, common, ridge):
    """Identify new matched-fold challengers and check them against the starting ridge."""
    eligible = deduplicate([r for r in records if valid_score(r, "bvg")])
    key = lambda r: (r["model"], r["phrasing"], r["code_hash"])
    common_keys = {key(r) for r in common}
    assert common_keys.issubset({key(r) for r in eligible})
    rows = []
    for r in eligible:
        if key(r) in common_keys:
            continue
        # The only changed pool has the single prescribed two-year maize partition.
        assert r["crop"] == "maize"
        assessment, baseline = r["bvg"], ridge["bvg"]
        years = [int(v.removeprefix("first tested in ")) for v in assessment["fold_names"]]
        assert len(years) == 2 and years[0] > years[1]
        assert assessment["fold_names"] == baseline["fold_names"]
        recent, earlier = assessment["folds"]
        ridge_recent, ridge_earlier = baseline["folds"]
        rows.append(dict(model=r["model"], prompt=r["phrasing"], candidate_id=r["code_hash"],
                         newer_year=years[0], newer_score=recent, newer_ridge=ridge_recent,
                         older_year=years[1], older_score=earlier, older_ridge=ridge_earlier,
                         passes_starting_gate=recent > ridge_recent and earlier > ridge_earlier))
    return rows


def verify_winners(candidates, ridge, original):
    # A tied maximum can have more than one compatible candidate. The published
    # gain is checked directly without reconstructing the original arrival order.
    valid_claims = [r for r in candidates if score(r["claim"]) is not None]
    top_claim = max(r["claim"] for r in valid_claims)
    tied = [r for r in valid_claims if r["claim"] == top_claim]
    compatible = [r for r in tied if close(r["true_r"] - ridge["true_r"], original["TG_claim"])]
    assert compatible and original["replaced_claim"] == 1
    for method, field in (("random", "TG_random"), ("bvg", "TG_bvg")):
        eligible = [ridge] + candidates
        highest = max(r[method]["c_hat"] for r in eligible)
        leaders = [r for r in eligible if r[method]["c_hat"] == highest]
        assert any(close(r["true_r"] - ridge["true_r"], original[field]) for r in leaders)
    assert close(original["TG_bvg"] - original["TG_random"], original["bvg_minus_random"])
    return dict(highest_claim=top_claim, tied_highest_claims=len(tied),
                compatible_claim_winners=len(compatible), claim_gain=original["TG_claim"],
                random_gain=original["TG_random"], matched_gain=original["TG_bvg"],
                matched_minus_random=original["bvg_minus_random"])


def summarise_pools(rows):
    summaries = []
    for crop in ("rice", "soybean", "maize"):
        subset = [r for r in rows if r["crop"] == crop]
        summaries.append(dict(scope=crop, pools=len(subset),
                              error_lower=sum(r["delta_mae"] < 0 for r in subset),
                              lower_error_lower_rank=sum(r["lower_error_and_lower_rank"] for r in subset),
                              **{k: mean(r[k] for r in subset) for k in MEASURES}))
    counts = ("pools", "error_lower", "lower_error_lower_rank")
    overall = dict(scope="overall", **{k: sum(r[k] for r in summaries) for k in counts},
                   **{k: mean(r[k] for r in summaries) for k in MEASURES})
    return summaries + [overall]


def selection_outcomes_for_lower_error(pools_scored, winners):
    """Count selected-model deployment outcomes in pools with lower matched MAE."""
    def pool_key(row):
        return row["crop"], row["task"], row["replicate"]

    changes = {pool_key(row): row["matched_minus_random"] for row in winners}
    keys = {pool_key(row) for row in pools_scored}
    if keys != changes.keys() or len(keys) != len(pools_scored) or len(keys) != len(winners):
        raise ValueError("Expected one selected-model comparison for each scored pool")

    counts = {group: Counter() for group in ("weaker", "unchanged", "stronger")}
    for row in pools_scored:
        if row["delta_mae"] >= 0:
            continue
        rank = row["delta_rho"]
        rank_group = "weaker" if rank < 0 else "stronger" if rank > 0 else "unchanged"
        change = changes[pool_key(row)]
        outcome = "higher" if change > 0 else "lower" if change < 0 else "equal"
        counts[rank_group][outcome] += 1

    return [dict(rank_agreement=group, pools=count.total(), higher=count["higher"],
                 equal=count["equal"], lower=count["lower"])
            for group, count in counts.items() if count]


def pool_contrast(winners, weights, contrast):
    by_task = defaultdict(list)
    for row in winners:
        by_task[row["task"]].append(row[contrast])
    assert len(by_task) == 16 and all(len(xs) == 3 for xs in by_task.values())
    parts = {k: weights[k] ** 2 * variance(xs) / len(xs) for k, xs in by_task.items()}
    var = sum(parts.values())
    df = var ** 2 / sum(v ** 2 / (len(by_task[k]) - 1) for k, v in parts.items())
    estimate = sum(weights[k] * mean(xs) for k, xs in by_task.items())
    margin = t.ppf(.975, df) * sqrt(var)
    low, high = estimate - margin, estimate + margin
    return dict(contrast=contrast, estimate=estimate, ci95_low=low, ci95_high=high, df=df)


def claim_choice_control(candidates, ridge, archived_gain):
    """Compare the highest claim with a uniform choice from the same valid claimants."""
    claimants = [r for r in candidates if score(r["claim"]) is not None]
    top_claim = max(r["claim"] for r in claimants)
    top = [r["true_r"] for r in claimants if r["claim"] == top_claim]
    assert all(close(value - ridge["true_r"], archived_gain) for value in top)
    highest = mean(top)
    uniform = mean(r["true_r"] for r in claimants)
    return dict(claimants=len(claimants), highest_minus_ridge=highest-ridge["true_r"],
                uniform_minus_ridge=uniform-ridge["true_r"], highest_minus_uniform=highest-uniform)


def joint_analysis(episodes):
    baselines, by_pool = read_pools(episodes)
    replay = read_json(next((RESULTS / "p4/analysis").glob("*/p4.json")))["primary"]
    retained, winners, screens, gate_additions = [], [], [], []
    claim_choices = []
    common_count = 0
    for (task, rep), records in sorted(by_pool.items()):
        eligible = [r for r in records if all_folds_valid(r) and score(r["true_r"]) is not None]
        common_count += len(eligible)
        ridge, candidates = baselines[task], deduplicate(eligible)
        pool_id = dict(crop=ridge["crop"], task=task, replicate=rep)
        for method in ("random", "bvg"):
            screens.append(dict(**pool_id, **rule_specific_screen(records, candidates, ridge, method)))
        gate_additions.extend(dict(**pool_id, **row) for row in gate_screen_additions(records, candidates, ridge))
        winners.append(dict(**pool_id, **verify_winners(candidates, ridge, replay["per_task_per_pool"][task][rep])))
        claim_choices.append(dict(**pool_id, **claim_choice_control(candidates, ridge, winners[-1]["claim_gain"])))
        for r in candidates:
            retained.append(dict(**pool_id, candidate_id=r["code_hash"], model=r["model"],
                                 prompt=r["phrasing"], claim=score(r["claim"]), random_score=r["random"]["c_hat"],
                                 matched_score=r["bvg"]["c_hat"], deployment_score=r["true_r"]))
    assert common_count == 814 and len(retained) == 712 and len(winners) == 48
    write_table("p4_rule_specific_screen.csv", screens)
    assert len(gate_additions) == 1 and not gate_additions[0]["passes_starting_gate"]
    write_table("p4_gate_screen_additions.csv", gate_additions)
    records = pools.load_pools(write_table("retained_candidates.csv", retained))
    rows = [pools.measure_pool(k, v) for k, v in sorted(records.items())]
    archived = {(r["task_id"], r["rep"]): r
                for r in read_csv(RESULTS / "bioinformatics_supplement/p4_pool_rankings.csv")}
    assert len(archived) == len(rows) == 48
    for row in rows:
        other = archived[row["task"], row["replicate"]]
        assert int(other["n_candidates"]) == row["candidates"]
        assert all(close(row[k], float(other[k])) for k in ("random_rho", "matched_rho"))
    write_table("per_pool.csv", rows)
    write_table("pool_summary.csv", summarise_pools(rows))
    write_table("selection_by_pool.csv", winners)
    write_table("selection_by_rank_change_lower_mae.csv", selection_outcomes_for_lower_error(rows, winners))
    paired = pool_contrast(winners, replay["weights"], "matched_minus_random")
    original = replay["estimates"]["bvg_minus_random"]
    assert all(close(paired[key], value) for key, value in
               zip(("estimate", "ci95_low", "ci95_high"), (original["estimate"], *original["ci"])))
    write_table("paired_selection_contrast.csv", [paired])
    assert len(claim_choices) == 48 and sum(row["claimants"] for row in claim_choices) == 686
    write_table("p4_claim_choice_by_pool.csv", claim_choices)
    comparisons = [pool_contrast(claim_choices, replay["weights"], name)
                   for name in ("highest_minus_ridge", "uniform_minus_ridge", "highest_minus_uniform")]
    write_table("p4_claim_choice_contrasts.csv", comparisons)


if __name__ == "__main__":
    DEST.mkdir(exist_ok=True, parents=True)
    episodes = index(read_csv(next((RESULTS / "p2/analysis").glob("*/episodes.csv"))))
    assert len(episodes) == 1008
    validation_labels(episodes)
    signed_error(episodes)
    joint_analysis(episodes)
