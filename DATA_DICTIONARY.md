# Data dictionary

## Keys and scores

A P2 episode is keyed by generator (`model`), `task_id`, prompt (`phrasing`), and repetition (`rep`, 0–2). A P3 reviewer branch adds `judge`. A P4 pool is keyed by `task_id` and repetition. P4 challenger files add the generator and wording. A ridge score file applies to the three pools for that task. `bvg/prereg_p2_manifest.json` lists the complete task registry and prompt wording.

A claim or review score is a correlation estimate. The deployment score is Pearson's `r` on held-out phenotypes. Signed error is the claim or report minus the corresponding deployment score. Absolute error is the absolute value of that difference. A blank CSV field or JSON null denotes an unavailable value. Read a zero as an observed numerical value unless an output explicitly defines it as an exact tie or zero difference.

The archived scores and the manuscript distinguish P2's initial pipeline, independent P3 scoring before feedback, and the final system reports after review. Final reporting error uses the deployment correlation of that branch's final model. P4 rank diagnostics exclude ridge, and the selection rules can retain it.

## Derived tables

| File in `derived/` | Unit and use |
| --- | --- |
| `p2_validation_labels.csv` | One row per prompt. Counts automatic validation labels for all planned runs and reports random-validation proportions (Table S2B). |
| `initial_episodes.csv` | One row per episode under the two primary prompts, including missing scores. |
| `signed_error_by_prompt.csv` | Claim, independent random-fold score, and deployment-score contrasts on the same 266 or 262 complete triples (Table S10). |
| `primary_review_contrasts.csv` | J3 minus J0 and J3 minus J1 final-system paired absolute-error contrasts with 97.5% intervals and unweighted direction counts. |
| `p3_overcorrection_by_crop.csv` | Reviewer-specific and shared denominators and overcorrection counts among initially inflated claims (Table S3B). |
| `review_stage_episodes.csv` and `review_stage_summary.csv` | Paired initial and final errors and stage contrasts on 532 runs (Table S12). |
| `report_tolerance_all_runs.csv` | Counts within 0.10 of deployment among 672 planned runs per reviewer, plus unverifiable outcomes (Table S15). |
| `retained_candidates.csv` | One row per eligible P4 challenger after within-pool code deduplication. Ridge is excluded. |
| `per_pool.csv` and `pool_summary.csv` | Matched and random MAE and Spearman rank agreement for identical challengers, by pool and crop (Figure 4 and Table S11). Changes are matched minus random. |
| `selection_by_rank_change_lower_mae.csv` | Higher, equal, or lower matched-selection performance among the 44 pools with lower matched MAE (main-text Table 2). |
| `selection_by_pool.csv` and `paired_selection_contrast.csv` | Archived rule-specific gains and the paired matched-minus-random selection contrast after crop balancing. |
| `selection_outcome_counts.csv` | Direction counts and mean deployment change for matched versus random selection (Table S14). |
| `p4_rule_specific_screen.csv` and `p4_gate_screen_additions.csv` | Candidate counts and winners under common and rule-specific screening (Note S4). |
| `p4_claim_choice_by_pool.csv` and `p4_claim_choice_contrasts.csv` | Highest-claim choice and uniform selection from the same valid claimants (Note S4). |
| `p4_exact_gate_by_pool.csv` and `p4_exact_gate_contrasts.csv` | Exact and sampled gate estimates by pool and overall (Note S4). |
| `soybean_ranking_by_pool.csv` and `soybean_ranking_summary.csv` | Matched and random rankings against pooled-line and within-family endpoints in 18 pools (Table S13). |
| `soybean_selected_by_pool.csv` and `soybean_selected_summary.csv` | Deployment outcomes for the same selected models on both soybean endpoints (Table S14 and Note S7). |
| `maize_validation_year_by_pool.csv` and `maize_validation_year_summary.csv` | Random, recent-year, earlier-year, and two-year rank agreement for six maize pools (Table S16). |

For the P4 eligibility screen, 814 challengers have finite internal and deployment scores before deduplication, and 712 remain after deduplication. The pool-level selection counts weight each pool once. Crop-balanced estimates weight the three crops equally and weight tasks equally within a crop.
