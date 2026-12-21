#!/usr/bin/env python3
"""1 kb TF x TF correlations with the compartment enrichment normalization.

Same normalization as tf_complex/scripts/compartment_rpkm_correlation.py --transform enrichment:
  1. per TF: signal per million (RPKM-like; bins are a fixed 1 kb, so CPM == RPKM up to a constant)
  2. per bin: divide by that bin's mean across TFs (observed / expected); mean 0 -> 1
  3. Pearson between TFs
Done separately within each modality (imputed, pred, raw), so each set's own shared baseline
(accessibility / activity) is removed before comparing sets.

Reuses the cached per-TF 1 kb columns written by build_bin1k_correlations.py
(bin1k/columns/<kind>/<TF>.npy); the imputed column there is log1p(smoothed counts), so it is
expm1'd back to counts first. No bigWig is re-scored.

Outputs under downstream/tf_hitag_pearson/bin1k_enrichment/:
  imputed_vs_pred_enrichment.{tsv,png}   raw_vs_imputed_enrichment.{tsv,png}
  also the plain (no enrichment) versions on the same bins, for a like-for-like comparison
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from build_bin1k_correlations import COL, plot_matrix, write_tsv

ROOT = Path("/work/users/d/y/dyy12/XuLab")
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_enrichment"


def load(kind: str) -> tuple[list[str], np.ndarray]:
    paths = sorted((COL / kind).glob("*.npy"))
    labs = [p.stem for p in paths]
    M = np.column_stack([np.load(p).astype(np.float32) for p in paths])
    if kind == "imputed":
        M = np.expm1(M)
    M[~np.isfinite(M)] = np.nan
    M[M < 0] = 0
    return labs, M


def per_million(M: np.ndarray) -> np.ndarray:
    tot = np.nansum(M, axis=0, keepdims=True)
    tot[tot == 0] = 1
    return M / tot * 1e6


def enrichment(M: np.ndarray) -> np.ndarray:
    mu = np.nanmean(M, axis=1, keepdims=True)
    mu[~np.isfinite(mu) | (mu == 0)] = 1.0
    return M / mu


def cross_pearson(A: np.ndarray, B: np.ndarray, keep: np.ndarray) -> np.ndarray:
    A, B = A[keep].astype(np.float64), B[keep].astype(np.float64)
    A = (A - A.mean(0)) / A.std(0)
    B = (B - B.mean(0)) / B.std(0)
    return (A.T @ B) / len(A)


def summarize(name: str, R: np.ndarray) -> str:
    n = len(R)
    d = np.diag(R)
    off = R[~np.eye(n, dtype=bool)]
    row = sum(int(np.nanargmax(R[i]) == i) for i in range(n))
    col_share = float(np.var(R.mean(0)) / np.var(R))
    s = (f"[{name}] n={n} matched_r_median={np.nanmedian(d):+.3f} offdiag_median={np.nanmedian(off):+.3f} "
         f"self_best_row={row}/{n} column_effect_share={col_share:.2f}")
    print(s, flush=True)
    return s


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    raw_l, raw = load("raw")
    imp_l, imp = load("imputed")
    pred_l, pred = load("pred")
    tfs = [t for t in imp_l if t in raw_l]
    ptfs = [t for t in pred_l if t in imp_l]
    raw = raw[:, [raw_l.index(t) for t in tfs]]
    imp_all = imp[:, [imp_l.index(t) for t in tfs]]
    imp_p = imp[:, [imp_l.index(t) for t in ptfs]]
    pred = pred[:, [pred_l.index(t) for t in ptfs]]
    print(f"bins {len(imp):,}; raw/imputed TFs {len(tfs)}; with pred {len(ptfs)}", flush=True)

    lines = []
    finite = np.isfinite(raw).all(1) & np.isfinite(imp_all).all(1)
    nz = (np.nansum(raw, 1) > 0) & (np.nansum(imp_all, 1) > 0)
    k = finite & nz
    for tag, f in [("plain", lambda M: per_million(M)), ("enrichment", lambda M: enrichment(per_million(M)))]:
        R = cross_pearson(f(raw), f(imp_all), k)
        write_tsv(OUT / f"raw_vs_imputed_{tag}.tsv", tfs, tfs, R)
        plot_matrix(OUT / f"raw_vs_imputed_{tag}.png", tfs, tfs, R, f"Raw vs Imputed, 1 kb, {tag}", numbers=False)
        lines.append(summarize(f"raw_vs_imputed_{tag}", R))

    finite = np.isfinite(imp_p).all(1) & np.isfinite(pred).all(1)
    nz = (np.nansum(imp_p, 1) > 0) & (np.nansum(pred, 1) > 0)
    k = finite & nz
    for tag, f in [("plain", lambda M: per_million(M)), ("enrichment", lambda M: enrichment(per_million(M)))]:
        R = cross_pearson(f(imp_p), f(pred), k)
        write_tsv(OUT / f"imputed_vs_pred_{tag}.tsv", ptfs, ptfs, R)
        plot_matrix(OUT / f"imputed_vs_pred_{tag}.png", ptfs, ptfs, R, f"Imputed vs Pred, 1 kb, {tag}", numbers=False)
        lines.append(summarize(f"imputed_vs_pred_{tag}", R))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print(f"[done] {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())