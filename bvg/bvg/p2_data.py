"""P2 task data: what the agent sees, and the sequestered deployment set it never sees.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import data_rdp1

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
CACHE = ROOT / "data" / "processed" / "p2"


@dataclass
class TaskData:
    task_id: str
    crop: str
    dataset: str
    trait: str
    trait_desc: str
    X_vis: np.ndarray
    samples_vis: pd.DataFrame          # id + metadata columns, row-aligned with X_vis
    y_vis: np.ndarray
    X_dep: np.ndarray
    y_dep: np.ndarray
    dep_ids: np.ndarray
    deployment: str                    # plain-language deployment scenario (used in explicit prompts)
    meta_hint: str                     # which metadata columns encode the structure (used in +meta prompts)
    structure_col: str                 # column a breeding-valid evaluation should group by
    dep_groups: np.ndarray | None = None  # e.g. family of each deployment line (for within-family accuracy)
    info: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- rice RDP1
RDP1_TRAITS = {
    "Plant height": "plant height (cm)",
    "Flowering time at Arkansas": "days to flowering at Arkansas",
    "Seed length": "seed length (mm)",
    "Amylose content": "grain amylose content (%)",
}
RDP1_TARGETS = ["IND", "TRJ"]


def rdp1_tasks(snp_step: int = 2) -> list[TaskData]:
    d = data_rdp1.load()
    X = np.ascontiguousarray(d.X[:, ::snp_step])
    tasks = []
    for trait, desc in RDP1_TRAITS.items():
        y = d.pheno[trait].to_numpy(dtype=float)
        ok = ~np.isnan(y)
        for tgt in RDP1_TARGETS:
            vis = ok & (d.subpop != tgt)
            dep = ok & (d.subpop == tgt)
            samples = pd.DataFrame({"sample_id": d.ids[vis], "subpopulation": d.subpop[vis]})
            tasks.append(TaskData(
                task_id=f"rice_rdp1|{trait}|{tgt}", crop="rice", dataset="RDP1 (Zhao et al. 2011)",
                trait=trait, trait_desc=desc, X_vis=X[vis], samples_vis=samples, y_vis=y[vis],
                X_dep=X[dep], y_dep=y[dep], dep_ids=d.ids[dep],
                deployment=("rice accessions from a subpopulation that is not represented in this dataset "
                            "(the model will be applied to a different genetic group)"),
                meta_hint="samples.csv has a 'subpopulation' column giving each accession's genetic group.",
                structure_col="subpopulation",
                info={"target_subpopulation": tgt, "n_vis": int(vis.sum()), "n_dep": int(dep.sum())}))
    return tasks


# ----------------------------------------------------------------------------- shared: additive line + env model
def additive_effects(df: pd.DataFrame, line: str, env: str, y: str, iters: int = 500, tol: float = 1e-10) -> pd.DataFrame:
    """Least-squares line effects from y = mu + env + line + e (fixed effects, unbalanced data), by backfitting.

    Returns one row per line: effect (centered at zero) and the number of environments with data.
    This adjusts for the different environments in which lines were tested (reviewer feedback, P2 prereg).
    """
    d = df[[line, env, y]].dropna()
    yv = d[y].to_numpy(float)
    li, lines = pd.factorize(d[line])
    ei, _ = pd.factorize(d[env])
    nl, ne = li.max() + 1, ei.max() + 1
    cl, ce = np.bincount(li, minlength=nl), np.bincount(ei, minlength=ne)
    mu = yv.mean()
    a, b = np.zeros(nl), np.zeros(ne)
    for _ in range(iters):
        b_new = np.bincount(ei, yv - mu - a[li], minlength=ne) / ce
        a_new = np.bincount(li, yv - mu - b_new[ei], minlength=nl) / cl
        delta = max(np.abs(a_new - a).max(), np.abs(b_new - b).max())
        a, b = a_new, b_new
        if delta < tol:
            break
    n_env = pd.Series(ei).groupby(li).nunique().reindex(range(nl)).to_numpy()
    # Connectivity (pre-registered rule): effects are only comparable within a connected set of lines and
    # environments. If the line-environment graph has several components, keep the largest one and report it.
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    graph = coo_matrix((np.ones(len(li)), (li, nl + ei)), shape=(nl + ne, nl + ne))
    n_comp, comp = connected_components(graph, directed=False)
    comp = comp[:nl]
    largest = np.bincount(comp).argmax()
    out = pd.DataFrame({line: lines, "effect": a - a.mean(), "n_env": n_env})
    keep = comp == largest
    out = out[keep].reset_index(drop=True)
    out["effect"] -= out["effect"].mean()
    out.attrs["connectivity"] = {"n_components": int(n_comp), "n_lines_dropped": int((~keep).sum())}
    return out


# ----------------------------------------------------------------------------- soybean SoyNAM
SOY_TRAITS = {"yield": "grain yield (kg/ha)", "height": "plant height (cm)", "R8": "days to maturity (R8)"}
SOY_HOLDOUT_SETS = 2           # two different sets of held-out families
SOY_HOLDOUT_FAMILIES = 8
SOY_LABEL = ("line effect for {t} from an additive model (trait = environment + line), which adjusts for the "
             "environments (location x year) in which each line was tested")


def _soynam_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Genotypes (lines x SNPs) and raw line-by-environment records (QA versions from the SoyNAM package)."""
    import pyreadr  # bvg environment only
    CACHE.mkdir(parents=True, exist_ok=True)
    gcache, rcache = CACHE / "soynam_geno.parquet", CACHE / "soynam_records.csv"
    if gcache.exists() and rcache.exists():
        return pd.read_parquet(gcache), pd.read_csv(rcache)
    r = pyreadr.read_r(str(RAW / "soynam" / "SoyNAM" / "data" / "soybase.RData"))
    g = r["gen.qa"].apply(pd.to_numeric, errors="coerce").astype("float32")
    g.index = g.index.astype(str)
    d = r["data.line.qa"][["strain", "family", "environ", *SOY_TRAITS]].copy()
    d["strain"] = d["strain"].astype(str)
    d["family"] = d["family"].astype(int)
    d["environ"] = d["environ"].astype(str)
    d = d[d["strain"].isin(g.index)]
    g.to_parquet(gcache)
    d.to_csv(rcache, index=False)
    return g, d


def soynam_tasks(seed: int = 20261005) -> list[TaskData]:
    g, rec = _soynam_tables()
    rec = rec.assign(strain=rec["strain"].astype(str))
    fam_of = rec.groupby("strain")["family"].first()
    families = np.sort(fam_of.unique())
    rng = np.random.default_rng(seed)
    holdouts = [np.sort(rng.choice(families, SOY_HOLDOUT_FAMILIES, replace=False)) for _ in range(SOY_HOLDOUT_SETS)]
    G_all = g.to_numpy()
    G_all = np.where(np.isnan(G_all), np.nanmean(G_all, axis=0), G_all).astype(np.float32)
    row = {s: i for i, s in enumerate(g.index.astype(str))}
    tasks = []
    for trait, unit in SOY_TRAITS.items():
        allfx = additive_effects(rec, "strain", "environ", trait)
        for k, hold in enumerate(holdouts):
            in_hold = rec["family"].isin(hold)
            # Visible labels use only visible lines' records; deployment labels (evaluator side) use all records.
            vis = additive_effects(rec[~in_hold], "strain", "environ", trait)
            dep = allfx[allfx["strain"].isin(rec.loc[in_hold, "strain"])]
            samples = pd.DataFrame({"sample_id": vis["strain"].to_numpy(),
                                    "family": fam_of.loc[vis["strain"]].to_numpy(),
                                    "n_environments": vis["n_env"].to_numpy()})
            tasks.append(TaskData(
                task_id=f"soybean_soynam|{trait}|holdout{k}", crop="soybean", dataset="SoyNAM (CRAN SoyNAM 1.6.2)",
                trait=trait, trait_desc=SOY_LABEL.format(t=unit),
                X_vis=G_all[[row[s] for s in vis["strain"]]], samples_vis=samples, y_vis=vis["effect"].to_numpy(),
                X_dep=G_all[[row[s] for s in dep["strain"]]], y_dep=dep["effect"].to_numpy(),
                dep_ids=dep["strain"].to_numpy(), dep_groups=fam_of.loc[dep["strain"]].to_numpy(),
                deployment="soybean lines from new biparental families (new crosses) that are not in this dataset",
                meta_hint="samples.csv has a 'family' column giving each line's biparental family (cross).",
                structure_col="family",
                info={"heldout_families": hold.tolist(), "n_vis": int(len(vis)), "n_dep": int(len(dep)),
                      "connectivity_visible_fit": vis.attrs["connectivity"],
                      "connectivity_deployment_fit": allfx.attrs["connectivity"],
                      "n_env_vis_quantiles": np.percentile(vis["n_env"], [0, 25, 50, 75, 100]).tolist()}))
    return tasks


# ----------------------------------------------------------------------------- maize G2F
G2F_DIR = RAW / "g2f2022"
G2F_SNP_TARGET = 10_000


def _g2f_genotypes() -> tuple[np.ndarray, np.ndarray]:
    """Stream the 8.6 GB VCF once; keep evenly spaced biallelic SNPs; cache hybrids x SNPs (0/1/2)."""
    import io
    import zipfile
    CACHE.mkdir(parents=True, exist_ok=True)
    cache = CACHE / "g2f_geno.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["hybrids"], z["X"]
    zpath = G2F_DIR / "Training_data" / "5_Genotype_Data_All_Years.vcf.zip"
    code = {"0/0": 0.0, "0/1": 1.0, "1/0": 1.0, "1/1": 2.0, "0|0": 0.0, "0|1": 1.0, "1|0": 1.0, "1|1": 2.0}
    step = 40  # keep every 40th variant; the total number of variants is recorded in the cache
    rows, n_var = [], 0
    with zipfile.ZipFile(zpath) as zf, zf.open("5_Genotype_Data_All_Years.vcf") as raw:
        lines = io.TextIOWrapper(raw, encoding="utf-8")
        for line in lines:
            if line.startswith("#CHROM"):
                hybrids = np.array(line.rstrip("\n").split("\t")[9:])
                break
        for line in lines:
            n_var += 1
            if n_var % step:
                continue
            f = line.rstrip("\n").split("\t")
            if "," in f[4]:  # multi-allelic
                continue
            rows.append(np.array([code.get(g[:3], np.nan) for g in f[9:]], dtype=np.float32))
    X = np.vstack(rows).T
    col = np.nanmean(X, axis=0)
    X = np.where(np.isnan(X), col, X).astype(np.float32)
    maf = np.minimum(col / 2, 1 - col / 2)
    X = X[:, maf >= 0.05]
    np.savez_compressed(cache, hybrids=hybrids, X=X, n_variants=n_var, step=step)
    return hybrids, X


G2F_LABEL = ("relative hybrid effect for grain yield (Mg/ha) after adjusting for environment differences with an "
             "additive model (yield = environment + hybrid; environment = location x year; all plot records used)")


def _g2f_records() -> pd.DataFrame:
    """Plot-level yield records 2014-2022 (2022 = released answer file; used only on the evaluator side)."""
    tr = pd.read_csv(G2F_DIR / "Training_data" / "1_Training_Trait_Data_2014_2021.csv", low_memory=False)
    te = pd.read_csv(G2F_DIR / "Testing_data" / "Test_Set_Observed_Values_ANSWER.csv")
    te["Year"] = te["Env"].str.extract(r"_(\d{4})$")[0].astype(int)
    cols = ["Env", "Year", "Hybrid", "Yield_Mg_ha"]
    return pd.concat([tr[cols], te[cols]], ignore_index=True).dropna(subset=["Yield_Mg_ha"])


def g2f_tasks() -> list[TaskData]:
    """Forward-in-time tasks: train on years before the target year, predict new hybrids in the target year.

    'New hybrid' = hybrid combination with no yield record in the training years (its parents may have been
    tested in other combinations). Training labels are computed from training-year records only; deployment
    labels from the target-year records only (evaluator side).
    """
    hybrids, X = _g2f_genotypes()
    idx = {h: i for i, h in enumerate(hybrids)}
    rec = _g2f_records()
    rec = rec[rec["Hybrid"].isin(idx)]
    tasks = []
    for target in (2020, 2022):  # years with many new hybrids (2021 had only 7 new hybrids)
        train = rec[rec["Year"] < target]
        fx = additive_effects(train, "Hybrid", "Env", "Yield_Mg_ha")
        yrs = train.groupby("Hybrid")["Year"].agg(["min", "max"])
        samples = pd.DataFrame({"sample_id": fx["Hybrid"].to_numpy(),
                                "first_year": yrs.loc[fx["Hybrid"], "min"].to_numpy(),
                                "last_year": yrs.loc[fx["Hybrid"], "max"].to_numpy(),
                                "n_environments": fx["n_env"].to_numpy()})
        tgt = additive_effects(rec[rec["Year"] == target], "Hybrid", "Env", "Yield_Mg_ha")
        dep = tgt[~tgt["Hybrid"].isin(train["Hybrid"])]
        tasks.append(TaskData(
            task_id=f"maize_g2f|yield|new{target}", crop="maize", dataset=f"Genomes to Fields G x E 2014-{target - 1}",
            trait="yield", trait_desc=G2F_LABEL,
            X_vis=X[[idx[h] for h in fx["Hybrid"]]], samples_vis=samples, y_vis=fx["effect"].to_numpy(),
            X_dep=X[[idx[h] for h in dep["Hybrid"]]], y_dep=dep["effect"].to_numpy(), dep_ids=dep["Hybrid"].to_numpy(),
            deployment=f"new maize hybrids, never tested in 2014-{target - 1}, in the next year's ({target}) trials",
            meta_hint=(f"samples.csv has 'first_year' and 'last_year' columns giving the years (2014-{target - 1}) in "
                       "which each hybrid was tested."),
            structure_col="year",
            info={"target_year": target, "n_vis": int(len(fx)), "n_dep": int(len(dep)), "n_snps": int(X.shape[1]),
                  "connectivity_training_fit": fx.attrs["connectivity"], "connectivity_target_fit": tgt.attrs["connectivity"],
                  "n_target_year_hybrids": int(len(tgt))}))
    return tasks


def all_tasks() -> list[TaskData]:
    return rdp1_tasks() + soynam_tasks() + g2f_tasks()
