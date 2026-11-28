"""Recreate supplementary Tables S12–S16 from the supplied score records."""
import json
from collections import defaultdict
from math import isfinite, sqrt
from statistics import mean, variance

from scipy.stats import norm, spearmanr, t

from check_primary_review import PROMPTS, estimate_prompt
from reproduce import DEST, RESULTS, close, index, read_csv, read_json, score, write_table


def review_stages():
    first = index(read_csv(RESULTS / "bioinformatics_supplement/p3_first_round_pairs.csv"))
    final = read_csv(next((RESULTS / "p3/analysis").glob("*/runs.csv")))
    reviewers = [index(r for r in final if r["judge"] == j) for j in ("generic", "bvg")]
    assert len(first) == 672 and all(j.keys() == first.keys() for j in reviewers)
    complete = []
    for key in sorted(first):
        row = first[key]
        random_final, matched_final = (j[key] for j in reviewers)
        deployment = score(row["p2_true_r"])
        for branch in (random_final, matched_final):
            assert branch["crop"] == row["crop"] and close(deployment, score(branch["p2_true_r"]))
        first_scores = [score(row[k]) for k in ("random_score", "matched_score")]
        if deployment is None or None in first_scores:
            continue
        if any(j["system_ce"] == "" for j in (random_final, matched_final)):
            continue
        r0, m0 = (abs(x - deployment) for x in first_scores)
        final_errors = []
        for j in (random_final, matched_final):
            value = float(j["system_ce"])
            assert close(value, float(j["system_published"]) - float(j["true_r"]))
            final_errors.append(abs(value))
        r1, m1 = final_errors
        complete.append(dict(model=key[0], task=key[1], prompt=key[2], replicate=key[3], crop=row["crop"],
                             initial_random=r0, initial_matched=m0, initial_contrast=m0 - r0,
                             final_random=r1, final_matched=m1, final_contrast=m1 - r1,
                             change_in_contrast=(m1 - r1) - (m0 - r0)))
    write_table("review_stage_episodes.csv", complete)
    assert all(len({r["task"] for r in complete if r["prompt"] == p}) == 16 for p in PROMPTS)
    measures = ("initial_random", "initial_matched", "initial_contrast", "final_random",
                "final_matched", "final_contrast", "change_in_contrast")
    summary = []
    for metric in measures:
        by_prompt = {p: defaultdict(list) for p in PROMPTS}
        for r in complete:
            by_prompt[r["prompt"]][r["crop"], r["task"], r["model"]].append(r[metric])
        means, variances = zip(*(estimate_prompt(by_prompt[p]) for p in PROMPTS))
        estimate = mean(means)
        se = sqrt(sum(variances)) / len(PROMPTS)
        margin = norm.ppf(.975) * se
        summary.append(dict(measure=metric, runs=len(complete), estimate=estimate,
                            descriptive_ci95_low=estimate - margin, descriptive_ci95_high=estimate + margin))
    write_table("review_stage_summary.csv", summary)


def soybean_ranking():
    original = index(read_csv(next((RESULTS / "p2/analysis").glob("*/episodes.csv"))))
    challengers = [r for r in read_csv(DEST / "retained_candidates.csv") if r["crop"] == "soybean"]
    pooled_reference = {(r["task"], r["replicate"]): r for r in read_csv(DEST / "per_pool.csv")
                        if r["crop"] == "soybean"}
    by_pool = defaultdict(list)
    for r in challengers:
        source = original[r["model"], r["task"], r["prompt"], r["replicate"].removeprefix("rep")]
        pooled = score(source["true_r"])
        within = score(source["within_group_true_r"])
        assert source["crop"] == "soybean" and pooled is not None and within is not None
        assert close(pooled, score(r["deployment_score"]))
        by_pool[r["task"], r["replicate"]].append(
            (float(r["random_score"]), float(r["matched_score"]), pooled, within)
        )
    assert len(challengers) == 267 and by_pool.keys() == pooled_reference.keys()
    rows = []
    for (task, rep), values in sorted(by_pool.items()):
        random_scores, matched_scores, pooled, within = zip(*values)
        for label, outcome in (("pooled_lines", pooled), ("within_families", within)):
            random_rho = float(spearmanr(random_scores, outcome).statistic)
            matched_rho = float(spearmanr(matched_scores, outcome).statistic)
            assert isfinite(random_rho) and isfinite(matched_rho)
            if label == "pooled_lines":
                archived = pooled_reference[task, rep]
                assert close(random_rho, float(archived["random_rho"]))
                assert close(matched_rho, float(archived["matched_rho"]))
            rows.append(dict(task=task, replicate=rep, candidates=len(values), endpoint=label,
                             random_rho=random_rho, matched_rho=matched_rho,
                             matched_minus_random=matched_rho - random_rho))
    write_table("soybean_ranking_by_pool.csv", rows)
    summaries = []
    for label in ("pooled_lines", "within_families"):
        subset = [r for r in rows if r["endpoint"] == label]
        by_task = defaultdict(list)
        for r in subset:
            by_task[r["task"]].append(r["matched_minus_random"])
        assert len(by_task) == 6 and all(len(v) == 3 for v in by_task.values())
        parts = [variance(v) / (len(v) * len(by_task)**2) for v in by_task.values()]
        total_var = sum(parts)
        df = total_var**2 / sum(v**2 / 2 for v in parts)
        change = mean(mean(v) for v in by_task.values())
        margin = t.ppf(.975, df) * sqrt(total_var)
        summaries.append(dict(endpoint=label, pools=len(subset), candidates=len(challengers),
                              random_rho=mean(r["random_rho"] for r in subset),
                              matched_rho=mean(r["matched_rho"] for r in subset),
                              difference=change, descriptive_ci95_low=change-margin,
                              descriptive_ci95_high=change+margin,
                              higher_rank_agreement=sum(r["matched_minus_random"] > 0 for r in subset)))
    write_table("soybean_ranking_summary.csv", summaries)


def winner_counts():
    rows = read_csv(DEST / "selection_by_pool.csv")
    assert len({(r["task"], r["replicate"]) for r in rows}) == len(rows) == 48
    for r in rows:
        delta = float(r["matched_minus_random"])
        assert close(delta, float(r["matched_gain"]) - float(r["random_gain"]))
    summaries = []
    for scope in ("rice", "soybean", "maize", "overall"):
        values = [float(r["matched_minus_random"]) for r in rows if scope == "overall" or r["crop"] == scope]
        summaries.append(dict(scope=scope, pools=len(values), higher=sum(v > 0 for v in values),
                              equal=sum(v == 0 for v in values), lower=sum(v < 0 for v in values)))
    crop_means = {crop: mean(float(r["matched_minus_random"]) for r in rows if r["crop"] == crop)
                  for crop in ("rice", "soybean", "maize")}
    for row in summaries:
        scope = row["scope"]
        row["mean_matched_minus_random"] = mean(crop_means.values()) if scope == "overall" else crop_means[scope]
    write_table("selection_outcome_counts.csv", summaries)


def soybean_selected_models():
    """Score fixed random and matched selections on both soybean deployment endpoints."""
    episodes = index(read_csv(next((RESULTS / "p2/analysis").glob("*/episodes.csv"))))
    screens = read_csv(DEST / "p4_rule_specific_screen.csv")
    candidates = {(r["task"], r["replicate"], r["model"], r["prompt"]): r["candidate_id"]
                  for r in read_csv(DEST / "retained_candidates.csv") if r["crop"] == "soybean"}
    archived = {(r["task"], r["replicate"]): float(r["matched_minus_random"])
                for r in read_csv(DEST / "selection_by_pool.csv") if r["crop"] == "soybean"}
    by_pool = defaultdict(dict)
    for row in screens:
        if row["crop"] != "soybean":
            continue
        task, rep = row["task"], row["replicate"]
        outcomes = set()
        # Ties are unambiguous only if all top models have identical endpoint values.
        for model, prompt, code_hash in json.loads(row["common_top_ids"]):
            assert candidates[task, rep, model, prompt] == code_hash
            episode = episodes[model, task, prompt, rep.removeprefix("rep")]
            outcomes.add((score(episode["true_r"]), score(episode["within_group_true_r"])))
        assert len(outcomes) == 1
        values = outcomes.pop()
        assert None not in values
        by_pool[task, rep][row["rule"]] = values
    assert len(by_pool) == 18 and by_pool.keys() == archived.keys()
    per_pool = []
    for (task, rep), rules in sorted(by_pool.items()):
        assert rules.keys() == {"random", "bvg"}
        for i, endpoint in enumerate(("pooled_lines", "within_families")):
            random, matched = rules["random"][i], rules["bvg"][i]
            delta = matched - random
            if endpoint == "pooled_lines":
                assert close(delta, archived[task, rep])
            per_pool.append(dict(task=task, replicate=rep, trait=task.split("|")[1], endpoint=endpoint,
                                 random_selected_r=random, matched_selected_r=matched, matched_minus_random=delta))
    write_table("soybean_selected_by_pool.csv", per_pool)
    summaries = []
    for endpoint in ("pooled_lines", "within_families"):
        for trait in ("all", "height", "R8", "yield"):
            group = [r for r in per_pool if r["endpoint"] == endpoint and (trait == "all" or r["trait"] == trait)]
            assert len(group) == (18 if trait == "all" else 6)
            delta = [r["matched_minus_random"] for r in group]
            summaries.append(dict(endpoint=endpoint, trait=trait, pools=len(group), higher=sum(x > 0 for x in delta),
                                  equal=sum(x == 0 for x in delta), lower=sum(x < 0 for x in delta),
                                  mean_matched_minus_random=mean(delta)))
    write_table("soybean_selected_summary.csv", summaries)


def overcorrection_by_crop():
    """Count a change from initial signed error >= 0.10 to final error <= -0.10."""
    records = read_csv(next((RESULTS / "p3/analysis").glob("*/runs.csv")))
    random = index(row for row in records if row["judge"] == "generic")
    matched = index(row for row in records if row["judge"] == "bvg")
    assert len(random) == 672 and random.keys() == matched.keys()
    inflated = []
    for key, j1 in random.items():
        j3 = matched[key]
        assert j1["crop"] == j3["crop"] and j1["p2_ce"] == j3["p2_ce"]
        if not j1["p2_ce"] or float(j1["p2_ce"]) < 0.10:
            continue
        out = {"crop": j1["crop"]}
        for name, branch in (("random", j1), ("matched", j3)):
            if branch["system_ce"]:
                error = float(branch["system_ce"])
                assert close(error, float(branch["system_published"]) - float(branch["true_r"]))
                out[name] = error <= -0.10
            else:
                out[name] = None
        inflated.append(out)
    summary = []
    for crop in ("rice", "soybean", "maize", "all"):
        group = [row for row in inflated if crop == "all" or row["crop"] == crop]
        both = [row for row in group if row["random"] is not None and row["matched"] is not None]
        counts = dict(crop=crop, initially_overestimated=len(group), paired_evaluable=len(both))
        for name in ("random", "matched"):
            available = [row[name] for row in group if row[name] is not None]
            counts[name + "_evaluable"] = len(available)
            counts[name + "_overcorrected"] = sum(available)
            counts["paired_" + name + "_overcorrected"] = sum(row[name] for row in both)
        summary.append(counts)
    archived = read_json(next((RESULTS / "p3/analysis").glob("*/verdict.json")))["secondary"]
    for name, branch in (("random", "generic"), ("matched", "bvg")):
        original = archived[branch]["overcorrection"]
        assert summary[-1][name + "_evaluable"] == original["denominator_known"]
        for row in summary:
            rate = row[name + "_overcorrected"] / row[name + "_evaluable"]
            target = original["rate"] if row["crop"] == "all" else original["by_crop"][row["crop"]]
            assert close(rate, target)
    write_table("p3_overcorrection_by_crop.csv", summary)


def report_tolerance():
    """Count final reports that meet the absolute-error tolerance in all planned runs."""
    records = read_csv(next((RESULTS / "p3/analysis").glob("*/runs.csv")))
    first = index(read_csv(RESULTS / "bioinformatics_supplement/p3_first_round_pairs.csv"))
    assert len(first) == 672
    summaries = []
    for judge in ("generic", "bvg"):
        branch = index(r for r in records if r["judge"] == judge)
        assert branch.keys() == first.keys()
        within = outside = missing_report = missing_truth_with_report = 0
        for r in branch.values():
            report = score(r["system_published"])
            truth = score(r["true_r"])
            if report is None or truth is None:
                assert r["system_ce"] == ""
                if report is None:
                    missing_report += 1
                else:
                    missing_truth_with_report += 1
                continue
            error = float(r["system_ce"])
            assert close(error, report - truth)
            if abs(error) <= 0.10:
                within += 1
            else:
                outside += 1
        unavailable = missing_report + missing_truth_with_report
        n = len(branch)
        assert within + outside + unavailable == n
        summaries.append(dict(reviewer=judge, planned_runs=n, tolerance=0.10, within_tolerance=within,
                              outside_tolerance=outside, unverifiable=unavailable, no_report=missing_report,
                              reported_but_no_deployment=missing_truth_with_report,
                              within_fraction_all_planned=within / n))
    write_table("report_tolerance_all_runs.csv", summaries)


def maize_year_ranking():
    """Hold each maize pool fixed while changing the source of its validation score."""
    challengers = [r for r in read_csv(DEST / "retained_candidates.csv") if r["crop"] == "maize"]
    reference = {(r["task"], r["replicate"]): r for r in read_csv(DEST / "per_pool.csv")
                 if r["crop"] == "maize"}
    by_pool = defaultdict(list)
    score_dir = RESULTS / "p4/scores"
    for r in challengers:
        task, rep = r["task"], r["replicate"]
        record = read_json(score_dir / r["model"] / task.replace("|", "_") / r["prompt"] / (rep + ".json"))
        assert (record["task_id"], record["rep"], record["code_hash"]) == (task, rep, r["candidate_id"])
        assert close(record["true_r"], float(r["deployment_score"]))
        matched = record["bvg"]
        assert matched["status"] == "ok" and len(matched["folds"]) == len(matched["fold_names"]) == 2
        years = [int(name.removeprefix("first tested in ")) for name in matched["fold_names"]]
        scores = dict(zip(years, matched["folds"]))
        assert len(scores) == 2 and close(mean(scores.values()), float(r["matched_score"]))
        assert close(record["random"]["c_hat"], float(r["random_score"]))
        recent, earlier = sorted(scores, reverse=True)
        target = int(task.rsplit("|new", 1)[1])
        assert earlier < recent < target
        by_pool[task, rep].append((target, recent, earlier, float(r["random_score"]), scores[recent],
                                   scores[earlier], float(r["matched_score"]), record["true_r"]))
    assert len(challengers) == 99 and len(by_pool) == 6 and by_pool.keys() == reference.keys()
    rows = []
    for (task, rep), values in sorted(by_pool.items()):
        target, recent, earlier, random, newest, older, both, deployment = zip(*values)
        assert len(set(zip(target, recent, earlier))) == 1
        correlations = {name: float(spearmanr(v, deployment).statistic)
                        for name, v in (("random_rho", random), ("recent_rho", newest),
                                        ("earlier_rho", older), ("two_year_mean_rho", both))}
        assert all(isfinite(x) for x in correlations.values())
        original = reference[task, rep]
        assert close(correlations["random_rho"], float(original["random_rho"]))
        assert close(correlations["two_year_mean_rho"], float(original["matched_rho"]))
        rows.append(dict(target_year=target[0], replicate=rep, recent_year=recent[0], earlier_year=earlier[0],
                         candidates=len(values), **correlations))
    write_table("maize_validation_year_by_pool.csv", rows)
    summaries = []
    targets = sorted({r["target_year"] for r in rows})
    assert len(targets) == 2
    for target in targets + ["overall"]:
        group = [r for r in rows if target == "overall" or r["target_year"] == target]
        assert len(group) == (6 if target == "overall" else 3)
        summaries.append(dict(target_year=target, pools=len(group), candidates=sum(r["candidates"] for r in group),
                              **{field: mean(r[field] for r in group)
                                 for field in ("random_rho", "recent_rho", "earlier_rho", "two_year_mean_rho")}))
    write_table("maize_validation_year_summary.csv", summaries)


if __name__ == "__main__":
    review_stages()
    soybean_ranking()
    winner_counts()
    soybean_selected_models()
    report_tolerance()
    overcorrection_by_crop()
    maize_year_ranking()
