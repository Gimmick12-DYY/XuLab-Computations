#!/usr/bin/env python3
"""Imputed vs Chromnitron inside open chromatin only (the bins the imputer is allowed to fill).

The unified imputer masks its calls to HEK293T_ATAC_union3 (open_chromatin_bed in
unified/configs/default.yaml) and unions them with the raw reads, so genome-wide the imputed
gain sits exactly in ATAC-open bins and every comparison picks up that shared mask. Here every
metric is computed on open bins only, so the mask itself gives no contrast.

Per modality, from the cached 1 kb columns (bin1k/columns/<kind>/<TF>.npy):
  pearson_plain        log CPM Pearson, open bins
  pearson_enrichment   compartment enrichment (per-million, / bin mean across TFs), open bins
  auroc                positives = top --top-frac of open bins by TF j's prediction;
                       score = TF i's track; own (i == j) vs other TFs' predictions
  auroc_gain           same, scoring the imputation gain (imputed - raw, counts) alone
Specificity = AUROC on own prediction - mean AUROC on other TFs' predictions.

Writes downstream/tf_hitag_pearson/bin1k_openbins/{summary.txt, per_tf_specificity.tsv, *.tsv}.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from build_bin1k_correlations import COL, REGIONS, load_regions, write_tsv

ROOT = Path("/work/users/d/y/dyy12/XuLab")
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_openbins"
OPEN_BED = ROOT / "data" / "HEK293T_ATAC_union3.bed.gz"
TOP_FRAC = 0.05
sys.path.insert(0, str(ROOT / "unified" / "scripts"))


def load(kind: str, tfs: list[str]) -> np.ndarray:
    M = np.column_stack([np.load(COL / kind / f"{t}.npy").astype(np.float32) for t in tfs])
    if kind == "imputed":
        M = np.expm1(M)
    M[~np.isfinite(M)] = 0
    M[M < 0] = 0
    return M


def logcpm(M):
    tot = M.sum(0, keepdims=True)
    tot[tot == 0] = 1
    return np.log1p(M / tot * 1e6)


def enrich(M):
    tot = M.sum(0, keepdims=True)
    tot[tot == 0] = 1
    X = M / tot * 1e6
    mu = X.mean(1, keepdims=True)
    mu[mu == 0] = 1
    return X / mu


def cross(A, B):
    A = (A - A.mean(0)) / (A.std(0) + 1e-12)
    B = (B - B.mean(0)) / (B.std(0) + 1e-12)
    return (A.T @ B) / len(A)


def auroc(S, P, frac):
    rk = np.column_stack([rankdata(S[:, i]) for i in range(S.shape[1])])
    out = np.empty((S.shape[1], P.shape[1]))
    for j in range(P.shape[1]):
        pos = P[:, j] >= np.quantile(P[:, j], 1 - frac)
        npos, nneg = pos.sum(), (~pos).sum()
        out[:, j] = (rk[pos].sum(0) - npos * (npos + 1) / 2) / (npos * nneg)
    return out


def describe(name, C):
    n = len(C)
    d = np.diag(C)
    others = (C.sum(1) - d) / (n - 1)
    best = sum(int(np.argmax(C[i]) == i) for i in range(n))
    s = (f"[{name}] own median {np.median(d):+.3f} | others {np.median(others):+.3f} | "
         f"specificity {np.median(d - others):+.3f} | own > others {int((d > others).sum())}/{n} | own best {best}/{n}")
    print(s, flush=True)
    return s, d - others


def main() -> int:
    from _regions import open_chromatin_bin_mask
    OUT.mkdir(parents=True, exist_ok=True)
    tfs = sorted(p.stem for p in (COL / "pred").glob("*.npy"))
    tfs = [t for t in tfs if (COL / "imputed" / f"{t}.npy").is_file() and (COL / "raw" / f"{t}.npy").is_file()]
    chroms, starts, ends = load_regions(REGIONS)
    regions = [f"{c}:{s}-{e}" for c, s, e in zip(chroms, starts, ends)]
    mask = open_chromatin_bin_mask(regions, OPEN_BED)
    print(f"{len(tfs)} TFs with raw/imputed/pred; open bins {int(mask.sum()):,} / {mask.size:,}", flush=True)
    R, I, P = (load(k, tfs)[mask] for k in ("raw", "imputed", "pred"))
    # imputation gain in count space: imputed track minus raw track after per-TF scaling to equal totals
    Rs = R / np.maximum(R.sum(0, keepdims=True), 1) * I.sum(0, keepdims=True)
    G = np.clip(I - Rs, 0, None)

    lines, spec = [], {}
    for tag, f in [("pearson_plain", logcpm), ("pearson_enrichment", enrich)]:
        for nm, A in [("raw", R), ("imputed", I)]:
            C = cross(f(A), f(P))
            write_tsv(OUT / f"{nm}_vs_pred_{tag}.tsv", tfs, tfs, C)
            s, sp = describe(f"{nm} vs pred, {tag}", C)
            lines.append(s)
            spec[f"{nm}_{tag}"] = sp
    for nm, A in [("raw", R), ("imputed", I), ("gain", G)]:
        C = auroc(logcpm(A), P, TOP_FRAC)
        write_tsv(OUT / f"{nm}_vs_pred_auroc.tsv", tfs, tfs, C)
        s, sp = describe(f"{nm} AUROC on top {TOP_FRAC:.0%} predicted open bins", C)
        lines.append(s)
        spec[f"{nm}_auroc"] = sp
    with (OUT / "per_tf_specificity.tsv").open("w") as fh:
        keys = list(spec)
        fh.write("tf\t" + "\t".join(keys) + "\n")
        for i, t in enumerate(tfs):
            fh.write(t + "\t" + "\t".join(f"{spec[k][i]:.4f}" for k in keys) + "\n")
    better = int((spec["imputed_auroc"] > spec["raw_auroc"]).sum())
    lines.append(f"AUROC specificity higher for imputed than raw in {better}/{len(tfs)} TFs")
    print(lines[-1], flush=True)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())