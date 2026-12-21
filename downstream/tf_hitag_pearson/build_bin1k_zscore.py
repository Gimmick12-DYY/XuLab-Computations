#!/usr/bin/env python3
"""1 kb imputed vs pred Pearson on ALL bins, then normalizations applied to the coefficients.

Bins: every 1 kb unified bin. No-coverage (NaN) bigWig values count as 0; no bin is dropped.
Tracks: same cached columns as build_bin1k_enrichment.py (imputed expm1'd back to counts,
pred = Chromnitron SA bigWig mean), per million per TF (does not change Pearson).

Matrices written (rows = imputed TF, columns = pred TF, same order):
  plain           Pearson r
  zcol            each column's coefficients z-scored
  zrow            each row's coefficients z-scored
  zcol_then_zrow  columns z-scored, then rows
  spqn            SpQN on the plain matrix with imputed cell count as the covariate
                  (same settings as apply_spqn_imputed_pred.py)

Outputs under downstream/tf_hitag_pearson/bin1k_zscore/.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from apply_spqn_imputed_pred import META, cell_counts, spqn_keep_diag
from build_bin1k_correlations import plot_matrix, write_tsv
from build_bin1k_enrichment import load, per_million

ROOT = Path("/work/users/d/y/dyy12/XuLab")
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_zscore"


def pearson_all_bins(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    A = np.nan_to_num(A, nan=0.0).astype(np.float64)
    B = np.nan_to_num(B, nan=0.0).astype(np.float64)
    A = (A - A.mean(0)) / A.std(0)
    B = (B - B.mean(0)) / B.std(0)
    return (A.T @ B) / len(A)


def zcol(R: np.ndarray) -> np.ndarray:
    return (R - R.mean(0, keepdims=True)) / R.std(0, keepdims=True)


def zrow(R: np.ndarray) -> np.ndarray:
    return (R - R.mean(1, keepdims=True)) / R.std(1, keepdims=True)


def summarize(name: str, R: np.ndarray) -> str:
    n = len(R)
    d = np.diag(R)
    row = sum(int(np.argmax(R[i]) == i) for i in range(n))
    col = sum(int(np.argmax(R[:, j]) == j) for j in range(n))
    beats = np.mean([(d[i] > np.delete(R[i], i)).mean() for i in range(n)])
    top5 = sum(int((np.delete(R[i], i) > d[i]).sum() < 5) for i in range(n))
    s = (f"[{name}] n={n} own_best_in_row={row}/{n} own_best_in_col={col}/{n} "
         f"own_beats_row={beats:.0%} own_in_row_top5={top5}/{n}")
    print(s, flush=True)
    return s


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    imp_l, imp = load("imputed")
    pred_l, pred = load("pred")
    tfs = [t for t in pred_l if t in imp_l]
    imp = per_million(np.nan_to_num(imp[:, [imp_l.index(t) for t in tfs]], nan=0.0))
    pred = per_million(np.nan_to_num(pred[:, [pred_l.index(t) for t in tfs]], nan=0.0))
    print(f"bins {len(imp):,} (all kept); TFs {len(tfs)}", flush=True)

    R = pearson_all_bins(imp, pred)
    cc = cell_counts(META)
    depth = np.array([cc[t] for t in tfs], dtype=float)
    mats = {
        "plain": R,
        "zcol": zcol(R),
        "zrow": zrow(R),
        "zcol_then_zrow": zrow(zcol(R)),
        "spqn": spqn_keep_diag(R, depth),
    }
    lines = []
    for tag, M in mats.items():
        write_tsv(OUT / f"imputed_vs_pred_{tag}.tsv", tfs, tfs, M)
        plot_matrix(OUT / f"imputed_vs_pred_{tag}.png", tfs, tfs, M, f"Imputed vs Pred, 1 kb all bins, {tag}", numbers=False)
        lines.append(summarize(tag, M))
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print(f"[done] {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
