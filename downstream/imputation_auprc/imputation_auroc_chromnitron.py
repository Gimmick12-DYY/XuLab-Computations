#!/usr/bin/env python
"""Per-TF AUROC/AUPRC of raw sc reads vs unified-imputed signal vs ATAC, with each TF's
Chromnitron HEK293T_SA predicted peaks as truth (1 kb bins, autosomes, blacklist removed).

Scores per bin:
  raw     = total raw reads (unified/work/<tf>/mm)
  imputed = cells positive in the unified imputed CSR (keep_raw union)
  atac    = max OmniATAC IDR peak signalValue overlapping the bin (0 if none)
Two evaluations per TF:
  genome   : positives = bins in the TF's predicted peaks; negatives = all other bins
  specific : same positives; negatives = bins predicted for any OTHER Chromnitron TF but not
             this one (open, bound-elsewhere sites -> tests TF specificity, not accessibility)
Usage: imputation_auroc_chromnitron.py <TF> <out_dir>
"""
import gzip, json, sys
from pathlib import Path
import numpy as np
import scipy.io, scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/work/users/d/y/dyy12/XuLab")
SA = Path("/users/x/u/xujie/HEK293T_SA")
OMNI = ROOT / "data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz"
BLACKLIST = ROOT / "downstream/cache/hg38-blacklist.v2.bed.gz"
AUTOS = {f"chr{i}" for i in range(1, 23)}
BIN = 1000


def read_regions(path):
    chroms, starts = [], []
    with open(path) as fh:
        for line in fh:
            c, se = line.split()[0].split(":")
            chroms.append(c); starts.append(int(se.split("-")[0]))
    return np.array(chroms), np.array(starts, dtype=np.int64)


def bed_bins(bed, off, nbin, value_col=None):
    """Per-bin max of value_col (or 1.0) over overlapping intervals."""
    v = np.zeros(nbin, dtype=np.float64)
    op = gzip.open if str(bed).endswith(".gz") else open
    with op(bed, "rt") as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if p[0] not in off:
                continue
            o, n = off[p[0]]
            s, e = max(int(p[1]) // BIN, 0), min((int(p[2]) - 1) // BIN, n - 1)
            if e >= s:
                x = float(p[value_col]) if value_col is not None else 1.0
                v[o + s:o + e + 1] = np.maximum(v[o + s:o + e + 1], x)
    return v


def scores(y, s):
    return {"auroc": float(roc_auc_score(y, s)), "auprc": float(average_precision_score(y, s))}


tf, out = sys.argv[1].upper(), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
w = ROOT / "unified/work" / tf.lower()
chroms, starts = read_regions(w / "impute/regions.tsv")
off = {}
for c in dict.fromkeys(chroms):
    idx = np.flatnonzero(chroms == c)
    assert np.all(starts[idx] == np.arange(len(idx)) * BIN), c
    off[c] = (int(idx[0]), len(idx))
nbin = len(chroms)
keep = (bed_bins(BLACKLIST, off, nbin) == 0) & np.isin(chroms, list(AUTOS))

truth = bed_bins(SA / tf / "processed/peaks.bed", off, nbin) > 0
other = np.zeros(nbin, dtype=bool)
for d in sorted(SA.iterdir()):
    if d.name != tf and (d / "processed/peaks.bed").is_file():
        other |= bed_bins(d / "processed/peaks.bed", off, nbin) > 0

raw = scipy.io.mmread(str(w / "mm/matrix.mtx.gz")).tocsr()
imp = sp.load_npz(w / "impute/matrix_csr.npz").tocsr()
assert raw.shape[0] == nbin and imp.shape[0] == nbin
S = {"raw": np.asarray(raw.sum(axis=1)).ravel().astype(np.float64),
     "imputed": np.asarray((imp > 0).sum(axis=1)).ravel().astype(np.float64),
     "atac": bed_bins(OMNI, off, nbin, value_col=6)}

rec = {"tf": tf, "n_cells": int(raw.shape[1]), "n_pos": int((truth & keep).sum())}
for mode, univ in (("genome", keep), ("specific", keep & (truth | other))):
    y = truth[univ]
    rec[f"{mode}_n_neg"] = int((~y).sum())
    rec[f"{mode}_prevalence"] = float(y.mean())
    for name, s in S.items():
        for k, v in scores(y, s[univ]).items():
            rec[f"{mode}_{k}_{name}"] = v
(out / f"{tf}.json").write_text(json.dumps(rec, indent=1))
print(json.dumps(rec), flush=True)
