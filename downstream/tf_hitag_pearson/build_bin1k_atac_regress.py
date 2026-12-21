#!/usr/bin/env python3
"""Regress measured accessibility (HEK293T OmniATAC) out of every 1 kb track, then correlate.

Tracks: raw HiTAG, imputed (cell-sum, 5-bin smoothed), Chromnitron predicted. All bins kept,
missing values = 0. Every track (and ATAC) is put on the same scale: log(x + m), m = median of
that track's nonzero values. Each track is then regressed on a cubic of log ATAC and the
residuals are correlated. Writes within-set TF x TF matrices, cross matrices and a summary.

Outputs: downstream/tf_hitag_pearson/bin1k_atac_regress/
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_bin1k_correlations import COL, REGIONS, chrom_groups, load_regions, score_bw, write_tsv

ROOT = Path("/work/users/d/y/dyy12/XuLab")
ATAC = ROOT / "downstream" / "tracks" / "atac_bulk_sources" / "1_OmniATAC_GSE302716_fc.signal.bigwig"
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_atac_regress"


def atac_column() -> np.ndarray:
    dest = COL / "atac" / "OmniATAC.npy"
    if not dest.is_file():
        chroms, starts, ends = load_regions(REGIONS)
        v = score_bw(str(ATAC), starts, ends, chrom_groups(chroms))
        dest.parent.mkdir(parents=True, exist_ok=True)
        np.save(dest, v)
    return np.load(dest)


def logscale(v: np.ndarray) -> np.ndarray:
    v = np.nan_to_num(v.astype(np.float64))
    v[v < 0] = 0
    nz = v[v > 0]
    m = float(np.median(nz)) if nz.size else 1.0
    return np.log(v + m).astype(np.float32)


def load(kind: str, tfs: list[str]) -> np.ndarray:
    cols = []
    for t in tfs:
        v = np.load(COL / kind / f"{t}.npy")
        if kind == "imputed":
            v = np.expm1(np.nan_to_num(v))
        cols.append(logscale(v))
    return np.column_stack(cols)


def zs(M: np.ndarray) -> np.ndarray:
    M = M - M.mean(0, dtype=np.float64).astype(np.float32)
    s = M.std(0, dtype=np.float64).astype(np.float32)
    s[s == 0] = 1
    return M / s


def residualize(M: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(X.astype(np.float64), M.astype(np.float64), rcond=None)[0]
    fit = (X @ beta.astype(np.float32))
    R = M - fit
    r2 = 1 - R.var(0) / M.var(0)
    return R, r2


def cross(A, B):
    return (zs(A).T @ zs(B) / len(A)).astype(np.float64)


def metrics(R: np.ndarray) -> str:
    n = len(R)
    d = np.diag(R)
    rb = sum(int(R[i].argmax() == i) for i in range(n))
    cb = sum(int(R[:, j].argmax() == j) for j in range(n))
    beats = np.mean([(d[i] > np.delete(R[i], i)).mean() for i in range(n)])
    off = R[~np.eye(n, dtype=bool)]
    colsh = np.var(R.mean(0)) / np.var(R)
    return (f"own_best_rows={rb}/{n} own_best_cols={cb}/{n} own_beats={beats:.3f} "
            f"matched_median={np.median(d):.3f} offdiag_median={np.median(off):.3f} column_share={colsh:.2f}")


def heat(ax, M, title, diag=False):
    v = 1.0 if M.min() >= 0 else max(np.percentile(np.abs(M[~np.eye(len(M), dtype=bool)]), 98), 0.05)
    im = ax.imshow(M, cmap="YlOrRd" if M.min() >= 0 else "RdBu_r", vmin=0 if M.min() >= 0 else -v, vmax=v)
    if diag:
        for i in range(len(M)):
            ax.add_patch(plt.Rectangle((i - .5, i - .5), 1, 1, fill=False, lw=.7, ec="black"))
    ax.set_xticks([]); ax.set_yticks([]); ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    a = logscale(atac_column())
    X = np.column_stack([np.ones_like(a), a, a ** 2, a ** 3]).astype(np.float32)
    all_tfs = sorted(p.stem for p in (COL / "raw").glob("*.npy"))
    pred_tfs = sorted(p.stem for p in (COL / "pred").glob("*.npy"))
    pred_tfs = [t for t in pred_tfs if t in all_tfs]
    print(f"bins {len(a):,}; TFs {len(all_tfs)}; with pred {len(pred_tfs)}", flush=True)
    raw, imp, pred = load("raw", all_tfs), load("imputed", all_tfs), load("pred", pred_tfs)
    ii = [all_tfs.index(t) for t in pred_tfs]
    lines = []
    sets = {}
    for tag in ["before", "after"]:
        if tag == "after":
            raw, r2r = residualize(raw, X); imp, r2i = residualize(imp, X); pred, r2p = residualize(pred, X)
            lines.append(f"ATAC R^2 (median): raw {np.median(r2r):.3f} imputed {np.median(r2i):.3f} pred {np.median(r2p):.3f}")
        W = {k: cross(M, M) for k, M in [("raw", raw[:, ii]), ("imputed", imp[:, ii]), ("pred", pred)]}
        C = {"imputed_vs_pred": cross(imp[:, ii], pred), "raw_vs_pred": cross(raw[:, ii], pred),
             "raw_vs_imputed_79": cross(raw, imp)}
        off = ~np.eye(len(pred_tfs), dtype=bool)
        for k, M in W.items():
            lines.append(f"[{tag}] within {k}, 43 TFs: median r {np.median(M[off]):.3f}")
            write_tsv(OUT / f"within_{k}_{tag}.tsv", pred_tfs, pred_tfs, M)
        for k, M in C.items():
            labs = all_tfs if k.endswith("79") else pred_tfs
            lines.append(f"[{tag}] {k}: {metrics(M)}")
            write_tsv(OUT / f"{k}_{tag}.tsv", labs, labs, M)
        sets[tag] = (W, C)
        print("\n".join(lines[-6:]), flush=True)
    R0 = sets["before"][1]["imputed_vs_pred"]
    o = np.argsort(R0.mean(0) + R0.mean(1))
    fig, ax = plt.subplots(2, 4, figsize=(26, 12))
    for r, tag in enumerate(["before", "after"]):
        W, C = sets[tag]
        for c, (k, M) in enumerate([("Imputed TF vs TF", W["imputed"]), ("Predicted TF vs TF", W["pred"]),
                                    ("Raw TF vs TF", W["raw"]), ("Imputed vs predicted", C["imputed_vs_pred"])]):
            M = M[np.ix_(o, o)]
            off = ~np.eye(len(M), dtype=bool)
            t = f"{k}, {'ATAC regressed out' if tag == 'after' else 'log scale'}\n"
            t += (f"median r = {np.median(M[off]):.2f}" if c < 3 else
                  f"own best {sum(int(M[i].argmax()==i) for i in range(len(M)))}/{len(M)} rows")
            heat(ax[r, c], M, t, diag=(c == 3))
    plt.tight_layout(); plt.savefig(OUT / "atac_regress_summary.png", dpi=110)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
