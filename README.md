# Auditing performance claims and model selection in agent-assisted genomic prediction

Qiaojuan Huang, Fumin Xiong, Xudong Luo, and Liang-Jie Zhang

Research materials for the November 26, 2026 manuscript. The study compares performance claims, independent review, and model selection for genomic prediction across 16 rice, soybean, and maize deployments.

## Reproduce the reported analyses

Use Python 3.11. The score-based workflow runs locally after dependency installation. It uses the supplied records and requires neither the original crop downloads nor access to an LLM service.

```bash
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in PowerShell. Run the following commands from the package root in order. Use a working copy if you want to preserve the archived outputs for comparison.

```bash
python -m pip install -r requirements.txt
python analysis/reproduce.py
python analysis/check_primary_review.py
python analysis/review_stages_and_selection.py
python analysis/exact_gate_replay.py
```

The four analysis commands regenerate the derived tables.

| Entry point | Manuscript outputs or checks |
| --- | --- |
| `analysis/reproduce.py` | Validation labels (Table S2B), signed-error decomposition (Table S10), candidate-pool diagnostics (Table S11 and Figure 4), selected-model outcomes for pools with lower error (main-text Table 2), and P4 eligibility, highest-claim, and selection checks (Notes S4 and S6). |
| `analysis/check_primary_review.py` | P3 primary paired contrasts and counts of improved, unchanged, and worsened reporting errors. |
| `analysis/review_stages_and_selection.py` | Overcorrection (Table S3B), stage comparison (Table S12), soybean endpoints and selected models (Tables S13 and S14), report tolerance (Table S15), and maize validation-year comparison (Table S16). |
| `analysis/exact_gate_replay.py` | Exact arrival-order expectation for the three P4 gate contrasts, compared with the original 1,000-order replay (Note S4). |

## Data and code

| Location | Contents |
| --- | --- |
| `crop_summary.csv` | Crop and overall summaries for Figure 2B–C and Tables S4 and S9. The P3 MAE and P4 rank summaries use different units and eligibility rules. |
| `derived/` | Full-precision analysis tables. See [the data dictionary](DATA_DICTIONARY.md) for units, keys, and manuscript references. |
| `bvg/results/p1_evolve/` | Configurations and scores for the 12 pilot runs and the archived pilot analysis. |
| `bvg/results/p2/` | Score records for all 1,008 generation episodes and the archived P2 episode table and summary. |
| `bvg/results/p3/` and `bvg/results/p3_xreview/` | Score and decision records for 2,016 main review branches and 672 cross-family review branches. |
| `bvg/results/p4/` | All 1,024 score files (1,008 challengers and 16 ridge controls) and the archived P4 selection replay. |
| `bvg/results/bioinformatics_supplement/` | Archived first-round paired scores and within-pool rank records. |
| `bvg/bvg/`, `bvg/experiments/`, and `bvg/candidates/library/` | Data preparation, evaluation, and experimental code for P1–P4, including the fixed ridge control. |
| [`bvg/candidates/snapshots.csv`](bvg/candidates/snapshots.csv) | Candidate program index for P2, P3, and P3 cross-family review. The source files are stored beside their score records as `ws/final_model.py`. |
| [`bvg/MODELS_P2.md`](bvg/MODELS_P2.md) | The seven P2 generator configurations, local weight download links and SHA-256 values, and the recorded API model ID. |
| [`bvg/prereg_p2_manifest.json`](bvg/prereg_p2_manifest.json) | P2 task definitions, split seeds, prompts, and checksums. |

## Run the original analysis entry points

Install the original-analysis dependencies from the package root, then run these commands from `bvg/`. These commands use the supplied score and decision records. They write new analysis outputs under `bvg/results/`.

```bash
python -m pip install -r requirements-experiments.txt
cd bvg
python -m experiments.p1_analyze
python -m experiments.p2_analyze --skip-rrblup
python -m experiments.p3_analyze
python -m experiments.p3_xreview_analyze
python -m experiments.p4_analyze
```

The archived P2 ridge-control results are supplied in the archived P2 verdict. After staging the three crop datasets, rerun `python -m experiments.p2_analyze` to refit that control. See [crop inputs and experiment setup](bvg/data/README.md) for source links, required paths, and runner requirements.

## Provenance and scope

This release preserves the study's numerical results and includes the experiment implementation and score-only projections of the original run records. The projections retain keys, scores, decisions, and fold-level quantities used by the original analyzers. The candidate archive contains the final model program for each included run or branch. Transcripts, free-text reviewer responses, error traces, intermediate scripts, and workspace data are excluded. The two archived P1 summary files use a repository-relative results path. The release copy of the P3 analyzer checks grid completeness against the same 16 IDs in the local task registry, so this check can run without loading crop genotypes.

The candidate index covers all 1,008 P2 episodes, 2,016 P3 branches, and 672 P3 cross-family branches. It links each archived score record to its program path and byte-level SHA-256, where available. The archive contains 911 P2 programs, 1,909 P3 branch snapshots, and 642 cross-family branch snapshots. P3 files capture the final state of each branch, including branches that retained the P2 program or ended with an error. The `comparison_with_p2` column records byte equality with the archived P2 program. A difference can include changes to comments or formatting. The index marks runs without a submitted program and four excluded failed programs. One contained a workstation path, one deleted workspace inputs, and two contained embedded serialized objects. All four score records remain in the release.

The score-based commands reproduce the reported analyses from saved records. Refitting included programs requires the crop inputs and a compatible execution environment. The P4 scorer uses P2 snapshots. Use the saved P4 scores for the reported selection analyses. Continuing the historical P3 conversations from their exact starting state also requires the original P2 transcripts and workspace files. See the [experiment setup](bvg/data/README.md) for prerequisites. The manuscript and its supplement describe the planned comparisons and decision rules. The original analyzers can regenerate the narrative reports from the included score records.

The [release checksums](SHA256SUMS.txt) cover every distributed file except the checksum list itself.

See [CITATION.cff](CITATION.cff) for authors and the release title. If this package is deposited in a repository, cite the versioned repository record together with the manuscript and the original crop data sources.
