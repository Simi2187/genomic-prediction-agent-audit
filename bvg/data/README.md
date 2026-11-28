# Crop inputs and experiment setup

The score-based reproductions in the [top-level README](../../README.md) use archived scores. The files below are needed when rebuilding the task inputs or running the experiment harness. Obtain them from the original providers and preserve the indicated paths relative to `bvg/`. The repository includes the original input checksum manifests for reference.

| Crop and source | Files required by the task loaders |
| --- | --- |
| Rice Diversity Panel 1, [44K MSU6 release](https://www.ricediversity.org/data/sets/44kgwas/) | `data/raw/rdp1/RiceDiversity.44K.germplasm.csv` and `data/raw/rdp1/RiceDiversity_44K_Phenotypes_34traits_PLINK.txt`. Extract `sativas413.ped` and `sativas413.map` from `RiceDiversity.44K.MSU6.Genotypes_PLINK.zip` into `data/raw/rdp1/RiceDiversity_44K_Genotypes_PLINK/`. |
| [SoyNAM 1.6.2](https://cran.r-project.org/package=SoyNAM) | Extract `SoyNAM/data/soybase.RData` from the source archive into `data/raw/soynam/`. The loader reads the `gen.qa` and `data.line.qa` objects. |
| [Genomes to Fields 2022 competition](https://doi.org/10.25739/tq5e-ak26) | Put `1_Training_Trait_Data_2014_2021.csv` and `5_Genotype_Data_All_Years.vcf.zip` in `data/raw/g2f2022/Training_data/` and `Test_Set_Observed_Values_ANSWER.csv` in `data/raw/g2f2022/Testing_data/`. The genotype ZIP stays compressed. |

Each `data/raw/<source>/SHA256SUMS.txt` records the source-stage checksums. Match each downloaded input to its recorded SHA-256. On Windows, use `Get-FileHash -Algorithm SHA256 <file>`. On macOS or Linux, use `shasum -a 256 <file>` or `sha256sum <file>`. The manifests also record other files in the original distributions. The loaders create caches under `data/processed/`. Refer to the individual providers for dataset citations and terms.

From `bvg/`, after installing `requirements-experiments.txt` from the package root, inspect the task grid as follows.

```bash
python -c "from bvg.p2_data import all_tasks; print([(t.task_id, len(t.y_vis), len(t.y_dep)) for t in all_tasks()])"
```

The experiment entry points are `python -m experiments.p1_evolve --help`, `python -m experiments.p2_run --help`, `python -m experiments.p3_run --help`, `python -m experiments.p3_xreview --help`, and `python -m experiments.p4_score --help`. The [P2 manifest](../prereg_p2_manifest.json) records the task definitions, split seeds, and prompts. The [model guide](../MODELS_P2.md) identifies the generator configurations. The generation and review runners use configured model backends. The [candidate index](../candidates/snapshots.csv) identifies the included program files and their score records. The P4 scorer uses the P2 `ws/final_model.py` files and rebuilds its data from the crop inputs. Use a separate `--out-root` for any new scoring attempt so the archived P4 scores remain available for comparison. The historical P3 review and repair runners also need the P2 transcripts and original workspace files. Set any needed credentials in your own environment.

Use an isolated execution environment to run archived or newly generated model-written programs. The original harness's per-fold directories and static checks are part of the experimental design and do not provide operating-system isolation.
