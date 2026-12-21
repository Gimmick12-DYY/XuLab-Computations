#!/usr/bin/env python
"""Genome-wide 1 kb AUPRC of raw sc reads vs unified-imputed signal vs ATAC mask,
scored against each TF's bulk ChIP peaks (hg38).

Per bin scores:
  raw     = total raw reads in the bin (sum over cells, unified/work/<tf>/mm)
  imputed = number of cells positive in the unified imputed CSR (keep_raw union)
  atac    = 1 if the bin overlaps HEK293T_ATAC_union3 (the imputation mask), else 0
Truth: bin overlaps >=1 bulk peak. Universe: all 1 kb bins minus hg38 blacklist.
"""
import gzip, json, sys
from pathlib import Path
import numpy as np
import scipy.io, scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path("/work/users/d/y/dyy12/XuLab")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/work/users/d/y/dyy12/XuLab/results_293T_analysis/imputation_auprc")
OUT.mkdir(parents=True, exist_ok=True)
D = ROOT / "data"
TRUTH = {
    "CTCF": D / "CTCF_majority2of3.bed",
    "MAZ": D / "MAZ_HEK293_peaks.bed",
    "NFYA": D / "NFYA_K562_peaks.bed",
    "ZBTB7A": D / "ZBTB7A_HEK293_peaks.bed",
    "ZIC2": D / "ZIC2_HEK293_peaks.bed",
    "ZNF282": D / "ZNF282_HEK293_peaks.bed",
    "ZNF777": D / "ZNF777_HEK293_peaks.bed",
}
ATAC = D / "HEK293T_ATAC_union3.bed.gz"
BLACKLIST = ROOT / "downstream/cache/hg38-blacklist.v2.bed.gz"
BIN = 1000


def read_regions(path):
    op = gzip.open if str(path).endswith(".gz") else open
    chroms, starts = [], []
    with op(path, "rt") as fh:
        for line in fh:
            r = line.split()[0]
            c, se = r.split(":")
            chroms.append(c)
            starts.append(int(se.split("-")[0]))
    return np.array(chroms), np.array(starts, dtype=np.int64)


def bed_mask(bed, offset, nbin):
    """Boolean over bins: bin overlaps any interval in bed."""
    mask = np.zeros(nbin, dtype=bool)
    op = gzip.open if str(bed).endswith(".gz") else open
    with op(bed, "rt") as fh:
        for line in fh:
            if line.startswith(("#", "track", "browser")):
                continue
            p = line.split("\t")
            c = p[0]
            if c not in offset:
                continue
            o, n = offset[c]
            s, e = int(p[1]) // BIN, (int(p[2]) - 1) // BIN
            s, e = max(s, 0), min(e, n - 1)
            if e >= s:
                mask[o + s:o + e + 1] = True
    return mask


def load_csr(path):
    try:
        return sp.load_npz(path).tocsr()
    except Exception:
        z = np.load(path)
        return sp.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=tuple(z["shape"]))


rows = []
offset = None
for tf, bed in TRUTH.items():
    w = ROOT / "unified/work" / tf.lower()
    chroms, starts = read_regions(w / "impute/regions.tsv")
    assert np.all(np.diff(starts[chroms == chroms[0]]) == BIN)
    off = {}
    for c in dict.fromkeys(chroms):
        idx = np.flatnonzero(chroms == c)
        assert np.all(starts[idx] == np.arange(len(idx)) * BIN), c
        off[c] = (int(idx[0]), len(idx))
    nbin = len(chroms)
    keep = ~bed_mask(BLACKLIST, off, nbin)
    truth = bed_mask(bed, off, nbin)
    atac = bed_mask(ATAC, off, nbin).astype(np.float64)

    raw = scipy.io.mmread(str(w / "mm/matrix.mtx.gz")).tocsr()
    assert raw.shape[0] == nbin
    raw_s = np.asarray(raw.sum(axis=1)).ravel()
    imp = load_csr(w / "impute/matrix_csr.npz")
    if imp.shape[0] != nbin:
        imp = imp.T.tocsr()
    assert imp.shape[0] == nbin, imp.shape
    imp_s = np.asarray((imp > 0).sum(axis=1)).ravel().astype(np.float64)

    y = truth[keep]
    rec = {"tf": tf, "truth_bed": str(bed), "n_bins": int(keep.sum()),
           "n_pos": int(y.sum()), "prevalence": float(y.mean()),
           "n_cells": int(raw.shape[1])}
    for name, s in (("raw", raw_s), ("imputed", imp_s), ("atac", atac)):
        s = s[keep]
        rec[f"auprc_{name}"] = float(average_precision_score(y, s))
        rec[f"auroc_{name}"] = float(roc_auc_score(y, s))
        rec[f"recall_nonzero_{name}"] = float((s[y] > 0).mean())
    rows.append(rec)
    print(json.dumps(rec), flush=True)

import csv
with open(OUT / "auprc_bulk_7tf.tsv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]), delimiter="\t")
    wr.writeheader(); wr.writerows(rows)
