"""Load the Rice Diversity Panel 1 (RDP1, Zhao et al. 2011) 44K SNP dataset.
"""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "rdp1"
PROCESSED = ROOT / "data" / "processed" / "rdp1"
PLINK = RAW / "RiceDiversity_44K_Genotypes_PLINK"


@dataclass
class RDP1:
    ids: np.ndarray          # NSFTV ids, shape (n,)
    X: np.ndarray            # float32 genotype matrix (n, m), 0/1/2, missing imputed by column mean
    snp_ids: np.ndarray      # (m,)
    chrom: np.ndarray        # (m,)
    pos_msu6: np.ndarray     # (m,) MSU6 coordinates as distributed
    subpop: np.ndarray       # (n,) subpopulation label, "UNK" if unavailable
    pheno: pd.DataFrame      # indexed by NSFTV id
    meta: dict


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_germplasm() -> pd.DataFrame:
    """Parse Supplementary Data 1; rows have trailing empty fields and footnotes."""
    rows = []
    with open(RAW / "RiceDiversity.44K.germplasm.csv", newline="", encoding="latin-1") as fh:
        reader = csv.reader(fh)
        next(reader)  # title line
        header = next(reader)[:12]
        for rec in reader:
            if len(rec) < 12 or not rec[2].strip().isdigit():
                continue
            rows.append(rec[:12])
    df = pd.DataFrame(rows, columns=header)
    df["NSFTV.ID"] = df["NSFTV.ID"].astype(int)
    return df.drop_duplicates("NSFTV.ID").set_index("NSFTV.ID")


def _parse_ped(n_snps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return fam ids and an (n, m) array of minor-allele counts with -1 for missing."""
    fam_ids, rows = [], []
    with open(PLINK / "sativas413.ped", encoding="ascii") as fh:
        for line in fh:
            parts = line.split()
            fam_ids.append(int(parts[1]))
            rows.append(np.frombuffer("".join(parts[6:]).encode("ascii"), dtype="S1"))
    alleles = np.vstack(rows).reshape(len(rows), n_snps, 2)
    geno = np.full((len(rows), n_snps), -1, dtype=np.int8)
    for j in range(n_snps):
        a = alleles[:, j, :]
        obs = a[a != b"0"]
        if obs.size == 0:
            continue
        vals, counts = np.unique(obs, return_counts=True)
        minor = vals[np.argmin(counts)] if len(vals) > 1 else None
        called = (a[:, 0] != b"0") & (a[:, 1] != b"0")
        if minor is None:
            geno[called, j] = 0
        else:
            geno[called, j] = (a[called, 0] == minor).astype(np.int8) + (a[called, 1] == minor).astype(np.int8)
    return np.array(fam_ids), geno


def build_cache(min_maf: float = 0.05, min_call: float = 0.9) -> Path:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    snp_map = pd.read_csv(PLINK / "sativas413.map", sep=r"\s+", header=None,
                          names=["chrom", "snp", "cm", "pos"])
    fam_ids, geno = _parse_ped(len(snp_map))
    called = geno >= 0
    call_rate = called.mean(axis=0)
    g = np.where(called, geno, 0).astype(np.float32)
    n_called = called.sum(axis=0).clip(min=1)
    freq = g.sum(axis=0) / (2 * n_called)
    maf = np.minimum(freq, 1 - freq)
    keep = (call_rate >= min_call) & (maf >= min_maf)
    col_mean = (g.sum(axis=0) / n_called).astype(np.float32)
    X = np.where(called, geno, col_mean).astype(np.float32)[:, keep]
    out = PROCESSED / "rdp1_qc.npz"
    np.savez_compressed(out, ids=fam_ids, X=X, snp=snp_map["snp"].values[keep],
                        chrom=snp_map["chrom"].values[keep], pos=snp_map["pos"].values[keep])
    meta = {
        "source": "ricediversity.org/data/sets/44kgwas (Zhao et al. 2011, Nat Commun 2:467)",
        "coordinates": "MSU6 (as distributed); MSU7 mapping file kept in raw dir",
        "n_individuals": int(X.shape[0]), "n_snps_raw": int(len(snp_map)), "n_snps_qc": int(X.shape[1]),
        "qc": {"min_maf": min_maf, "min_call_rate": min_call, "missing": "column mean imputation"},
        "raw_sha256": {p.name: sha256(p) for p in sorted(PLINK.glob("sativas413.*"))},
    }
    (PROCESSED / "rdp1_qc.meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out


def load(rebuild: bool = False) -> RDP1:
    cache = PROCESSED / "rdp1_qc.npz"
    if rebuild or not cache.exists():
        build_cache()
    z = np.load(cache, allow_pickle=True)
    ids = z["ids"]
    germ = read_germplasm()
    subpop = np.array([germ["Sub-population"].get(i, "UNK") if i in germ.index else "UNK" for i in ids])
    pheno = pd.read_csv(RAW / "RiceDiversity_44K_Phenotypes_34traits_PLINK.txt", sep="\t")
    pheno.columns = [c.strip() for c in pheno.columns]
    pheno = pheno.set_index("NSFTVID").reindex(ids)
    meta = json.loads((PROCESSED / "rdp1_qc.meta.json").read_text(encoding="utf-8"))
    return RDP1(ids=ids, X=z["X"], snp_ids=z["snp"], chrom=z["chrom"], pos_msu6=z["pos"],
                subpop=subpop, pheno=pheno, meta=meta)
