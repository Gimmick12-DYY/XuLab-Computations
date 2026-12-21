#!/usr/bin/env python3
"""Correlate 1 kb tracks using only each TF's top bins (its peaks), to look for a diagonal.

Tracks: raw HiTAG, imputed (cell-sum, 5-bin smoothed), Chromnitron predicted. All bins, missing = 0.
Every track gets the same transform: log(x + m), m = median of that track's nonzero values.

Top bins of a track, at cutoff q (fraction of all 1 kb bins), chosen two ways:
  top       highest log value of the track itself
  specific  highest log value minus the bin's mean over all tracks of that set (TF-specific peaks)

For a pair (A_i, B_j): Pearson r over the union of A_i's and B_j's top bins, and the Jaccard
overlap of the two top-bin sets. Matrices for imputed vs pred (43), raw vs pred (43) and the
raw vs imputed control (79).

Outputs: downstream/tf_hitag_pearson/bin1k_topbins/
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_bin1k_atac_regress import load, metrics
from build_bin1k_correlations import COL, write_tsv

ROOT = Path("/work/users/d/y/dyy12/XuLab")
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_topbins"
CUTOFFS = [0.001, 0.01, 0.05]
MODES = ["top", "specific"]


def top_sets(M: np.ndarray, q: float, mode: str) -> list[np.ndarray]:
    k = max(int(round(q * len(M))), 10)
    S = M - M.mean(1, keepdims=True) if mode == "specific" else M
    return [np.sort(np.argpartition(-S[:, t], k)[:k]) for t in range(M.shape[1])]


def pair_matrices(A, B, TA, TB) -> tuple[np.ndarray, np.ndarray]:
    R = np.zeros((A.shape[1], B.shape[1]))
    J = np.zeros_like(R)
    for i in range(A.shape[1]):
        for j in range(B.shape[1]):
            idx = np.union1d(TA[i], TB[j])
            J[i, j] = (len(TA[i]) + len(TB[j]) - len(idx)) / len(idx)
            R[i, j] = np.corrcoef(A[idx, i], B[idx, j])[0, 1]
    return np.nan_to_num(R), J


def heat(ax, M, title):
    off = M[~np.eye(len(M), dtype=bool)]
    if M.min() >= 0:
        im = ax.imshow(M, cmap="YlOrRd", vmin=0, vmax=max(np.percentile(off, 99), 1e-3))
    else:
        v = max(np.percentile(np.abs(off), 98), 0.05)
        im = ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v)
    for i in range(len(M)):
        ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, lw=.7, ec="black"))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    all_tfs = sorted(p.stem for p in (COL / "raw").glob("*.npy"))
    pred_tfs = [t for t in sorted(p.stem for p in (COL / "pred").glob("*.npy")) if t in all_tfs]
    raw, imp, pred = load("raw", all_tfs), load("imputed", all_tfs), load("pred", pred_tfs)
    ii = [all_tfs.index(t) for t in pred_tfs]
    print(f"bins {len(raw):,}; TFs {len(all_tfs)}; with pred {len(pred_tfs)}", flush=True)
    lines, figs = [], {}
    for mode in MODES:
        for q in CUTOFFS:
            Tr, Ti, Tp = top_sets(raw, q, mode), top_sets(imp, q, mode), top_sets(pred, q, mode)
            comps = {"imputed_vs_pred": (imp[:, ii], pred, [Ti[k] for k in ii], Tp, pred_tfs),
                     "raw_vs_pred": (raw[:, ii], pred, [Tr[k] for k in ii], Tp, pred_tfs),
                     "raw_vs_imputed_79": (raw, imp, Tr, Ti, all_tfs)}
            for name, (A, B, TA, TB, labs) in comps.items():
                R, J = pair_matrices(A, B, TA, TB)
                tag = f"{name}_{mode}_q{q:g}"
                write_tsv(OUT / f"{tag}_r.tsv", labs, labs, R)
                write_tsv(OUT / f"{tag}_jaccard.tsv", labs, labs, J)
                lines.append(f"[{mode} top {q:.1%}] {name} r: {metrics(R)}")
                lines.append(f"[{mode} top {q:.1%}] {name} jaccard: {metrics(J)}")
                print("\n".join(lines[-2:]), flush=True)
                if name == "imputed_vs_pred":
                    figs[(mode, q)] = (R, J)
    R0 = figs[("top", CUTOFFS[1])][0]
    o = np.argsort(R0.mean(0) + R0.mean(1))
    for k, kind in enumerate(["r", "jaccard"]):
        fig, ax = plt.subplots(len(MODES), len(CUTOFFS), figsize=(7 * len(CUTOFFS), 6.5 * len(MODES)))
        for a, mode in enumerate(MODES):
            for b, q in enumerate(CUTOFFS):
                M = figs[(mode, q)][k][np.ix_(o, o)]
                rb = sum(int(M[i].argmax() == i) for i in range(len(M)))
                heat(ax[a, b], M, f"{mode} {q:.1%} bins, {'Pearson r' if kind == 'r' else 'Jaccard'}\n"
                                  f"own best {rb}/{len(M)} rows")
        plt.tight_layout(); plt.savefig(OUT / f"imputed_vs_pred_topbins_{kind}.png", dpi=110); plt.close()
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
