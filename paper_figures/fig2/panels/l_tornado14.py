"""Fig 2 round 14 tornados (source downstream/fig2_qc/r14_variants.py; spec round13/SPEC14.md). Rows = round 11
ChIP-differential peaks (padj < 0.05, LFC > 1), distal (A), + motif (B), with our tracks from top-25% cells (C) or as
log2 ours / 78-TF pool (D, diverging). Style as j_tornado.py. Outputs fig2_tornado_r14A, r14A_imputed, r14B, r14C, r14D."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import style  # noqa: E402

CHIPC = LinearSegmentedColormap.from_list("chip", ["#FFFFFF", "#9E9E9E", "#1A1A1A"])
OURC = LinearSegmentedColormap.from_list("ours", ["#FFFFFF", "#FDBB84", "#E34A33", "#7F0000"])
IMPC = LinearSegmentedColormap.from_list("imp", ["#FFFFFF", "#9ECAE1", "#3182BD", "#08306B"])
DIV = LinearSegmentedColormap.from_list("div", ["#2166AC", "#92C5DE", "#FFFFFF", "#F4A582", "#B2182B"])
BLK = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]


def render(z, cols, name, title, out):
    style.use()
    blk = z["block"]; names = [str(b) for b in z["block_names"]]; edges = np.r_[0, np.cumsum(z["block_n"])]
    fig = style.figure_mm(183, 200); L = 0.15; w = (0.99 - L) / len(cols)
    for j, (X, ttl, cm, xt, dv) in enumerate(cols):
        fin = X[np.isfinite(X)]
        vmax = float(np.percentile(np.abs(fin[fin != 0]), 98)) if dv else (float(np.percentile(fin[fin > 0], 98)) if (fin > 0).any() else 1.0)
        axp = fig.add_axes([L + j * w + 0.004, 0.80, w - 0.008, 0.09]); x = np.arange(X.shape[1])
        for b in range(6):
            if (blk == b).any():
                axp.plot(x, np.nanmean(X[blk == b], 0), color=BLK[b], lw=0.6)
        if dv:
            axp.axhline(0, color="#9E9E9E", lw=0.3)
        axp.set_xticks([]); axp.tick_params(labelsize=4.5, length=1, pad=1); axp.set_title(ttl, fontsize=5.5, pad=2)
        for s_ in ("top", "right"):
            axp.spines[s_].set_visible(False)
        ax = fig.add_axes([L + j * w + 0.004, 0.10, w - 0.008, 0.68]); cmc = cm.copy(); cmc.set_bad("#D9D9D9")
        im = ax.imshow(np.ma.masked_invalid(X), aspect="auto", cmap=cmc, vmin=-vmax if dv else 0, vmax=vmax, interpolation="nearest", rasterized=True)
        for e in edges[1:-1]:
            if 0 < e < edges[-1]:
                ax.axhline(e - .5, color="#1A1A1A", lw=0.4)
        first = j == 0 or xt[0] != cols[j - 1][3][0]
        ax.set_yticks([]); ax.set_xticks([0, (X.shape[1] - 1) / 2, X.shape[1] - 1], xt if first else ["", "0", ""], fontsize=4.5)
        ax.tick_params(axis="x", length=1, pad=1)
        if j == 0:
            for b in range(6):
                if edges[b + 1] > edges[b]:
                    ax.text(-0.06, 1 - (edges[b] + edges[b + 1]) / 2 / edges[-1], f"{names[b]}\n(n = {edges[b + 1] - edges[b]:,})",
                            transform=ax.transAxes, ha="right", va="center", fontsize=5, color=BLK[b])
        cax = ax.inset_axes([0.1, -0.07, 0.8, 0.012]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.3)
        tk = [-vmax, 0, vmax] if dv else [0, vmax]; cb.set_ticks(tk); cb.set_ticklabels([f"{v:.2g}" for v in tk]); cb.ax.tick_params(labelsize=4, length=1, pad=1)
    fig.text(0.57, 0.955, title, ha="center", va="top", fontsize=6.5)
    style.save(fig, out, name, raster_dpi=600)


def main(src, out):
    sm = lambda A: gaussian_filter1d(A.astype(float), sigma=2, axis=1); x2 = ["-2 kb", "0", "+2 kb"]
    T = {"A": "distal ChIP-differential peaks (round 11, > 1 kb from TSS, not CpG-island-like)",
         "B": "distal ChIP-differential peaks with the ChIP TF's motif, centred on the motif (ZNF777: no motif model)",
         "C": "distal ChIP-differential peaks; our tracks from the top 25% of cells per TF (FRiP outside ChIP regions)",
         "D": "distal ChIP-differential peaks; our track = log2 (our TF / 78-TF pool), CPM, sigma 100 bp"}
    for V in "ABCD":
        f = Path(src) / f"tornado14_{V}.npz"
        if not f.exists():
            continue
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]; dv = str(z["mode"]) == "ratio"; lab = str(z["ours_label"])
        cols = [(sm(z["chip"][i]), f"{t}\nChIP", CHIPC, x2, False) for i, t in enumerate(tfs)] + \
               [(z["ours"][i].astype(float) if dv else sm(z["ours"][i]), f"{t}\n{lab}", DIV if dv else OURC, x2, dv) for i, t in enumerate(tfs)]
        render(z, cols, f"fig2_tornado_r14{V}", f"Round 14{V}: {T[V]}, ±2 kb; bulk ChIP (grey)", out)
        if V == "A" and "imp" in z.files:
            cols = [(z["imp"][i].astype(float), f"{t}\nours (imputed)", IMPC, ["-10 kb", "0", "+10 kb"], False) for i, t in enumerate(tfs)]
            render(z, cols, "fig2_tornado_r14A_imputed", "Round 14A, same rows: our imputed (Mdrop5, 1 kb bins, ±10 kb; grey = outside mask)", out)
