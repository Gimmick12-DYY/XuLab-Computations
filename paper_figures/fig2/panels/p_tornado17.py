"""Fig 2 round 17 tornados (source downstream/fig2_qc/r17_specific.py; spec round13/SPEC17.md). Rows = ChIP-specific
sites without DESeq2 (A strict uniqueness, B z-score margin), motif-centred, + random ATAC control block (grey label).
ChIP = CPM (no inputs); ours = log2 ratio to the 78-TF pool or to the depth-matched other 5 (bg5); _agg = 50 row groups
per block. Outputs fig2_tornado_r17{A,B}(_agg, _bg5_agg, _imputed, _chiponly)."""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import style  # noqa: E402

CHIPC = LinearSegmentedColormap.from_list("chip", ["#FFFFFF", "#9E9E9E", "#1A1A1A"])
IMPC = LinearSegmentedColormap.from_list("imp", ["#FFFFFF", "#9ECAE1", "#3182BD", "#08306B"])
DIV = LinearSegmentedColormap.from_list("div", ["#2166AC", "#92C5DE", "#FFFFFF", "#F4A582", "#B2182B"])
BLK = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02", "#7F7F7F"]


def render(blk_n, names, cols, name, title, out):
    style.use(); edges = np.r_[0, np.cumsum(blk_n)]; blk = np.repeat(np.arange(len(blk_n)), blk_n)
    fig = style.figure_mm(183, 200); L = 0.15; w = (0.99 - L) / len(cols)
    for j, (X, ttl, cm, xt, dv) in enumerate(cols):
        fin = X[np.isfinite(X)]
        vmax = float(np.percentile(np.abs(fin[fin != 0]), 98)) if dv else (float(np.percentile(fin[fin > 0], 98)) if (fin > 0).any() else 1.0)
        axp = fig.add_axes([L + j * w + 0.004, 0.80, w - 0.008, 0.09])
        for b in range(len(blk_n)):
            if (blk == b).any():
                axp.plot(np.nanmean(X[blk == b], 0), color=BLK[b], lw=0.6, ls="--" if b == 6 else "-")
        if dv:
            axp.axhline(0, color="#9E9E9E", lw=0.3)
        axp.set_xticks([]); axp.tick_params(labelsize=4.5, length=1, pad=1); axp.set_title(ttl, fontsize=5.5, pad=2)
        for s_ in ("top", "right"):
            axp.spines[s_].set_visible(False)
        ax = fig.add_axes([L + j * w + 0.004, 0.10, w - 0.008, 0.68]); cmc = cm.copy(); cmc.set_bad("#D9D9D9")
        im = ax.imshow(np.ma.masked_invalid(X), aspect="auto", cmap=cmc, vmin=-vmax if dv else 0, vmax=vmax, interpolation="nearest", rasterized=True)
        for e in edges[1:-1]:
            ax.axhline(e - .5, color="#1A1A1A", lw=0.4)
        first = j == 0 or xt[0] != cols[j - 1][3][0]
        ax.set_yticks([]); ax.set_xticks([0, (X.shape[1] - 1) / 2, X.shape[1] - 1], xt if first else ["", "0", ""], fontsize=4.5)
        ax.tick_params(axis="x", length=1, pad=1)
        if j == 0:
            for b in range(len(blk_n)):
                if edges[b + 1] > edges[b]:
                    ax.text(-0.06, 1 - (edges[b] + edges[b + 1]) / 2 / edges[-1], f"{names[b]}\n({edges[b + 1] - edges[b]:,} rows)",
                            transform=ax.transAxes, ha="right", va="center", fontsize=4.8, color=BLK[b])
        cax = ax.inset_axes([0.1, -0.07, 0.8, 0.012]); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.3)
        tk = [-vmax, 0, vmax] if dv else [0, vmax]; cb.set_ticks(tk); cb.set_ticklabels([f"{v:.2g}" for v in tk]); cb.ax.tick_params(labelsize=4, length=1, pad=1)
    fig.text(0.57, 0.955, title, ha="center", va="top", fontsize=6.2)
    style.save(fig, out, name, raster_dpi=600)


def main(src, out):
    sm = lambda A: gaussian_filter1d(A.astype(float), sigma=3, axis=1); x2 = ["-2 kb", "0", "+2 kb"]
    D = {"A": "unique to one ChIP (no other ChIP peak ±250 bp), distal, non-HOT, top by fold enrichment",
         "B": "within-ChIP z > 1.5 and margin > 1 over the other 5, distal, non-HOT"}
    for V in "AB":
        f = Path(src) / f"tornado17_{V}.npz"
        if not f.exists():
            continue
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]; nm = [str(x) for x in z["block_names"]]; bn = z["block_n"]
        chipc = [(sm(z["chip"][i]), f"{t}\nChIP", CHIPC, x2, False) for i, t in enumerate(tfs)]
        render(bn, nm, chipc, f"fig2_tornado_r17{V}_chiponly", f"Round 17{V} ChIP-specific sites ({D[V]}); bulk ChIP CPM; bottom = random ATAC control", out)
        render(bn, nm, chipc + [(z["ratio_pool"][i], f"{t}\nlog2 ours/pool", DIV, x2, True) for i, t in enumerate(tfs)],
               f"fig2_tornado_r17{V}", f"Round 17{V} ({D[V]}): bulk ChIP CPM; our TF / 78-TF pool, log2 (depth-scaled, σ 150 bp)", out)
        an = z["agg_n"]
        for key, lab, suf in (("agg_pool", "ours/pool", "_agg"), ("agg_bg5", "ours/other 5", "_bg5_agg")):
            cols = [(z["agg_chip"][i], f"{t}\nChIP", CHIPC, x2, False) for i, t in enumerate(tfs)] + \
                   [(z[key][i], f"{t}\nlog2 {lab}", DIV, x2, True) for i, t in enumerate(tfs)]
            render(an, nm, cols, f"fig2_tornado_r17{V}{suf}", f"Round 17{V}, rows averaged in groups (≤ 50 per block): bulk ChIP CPM; log2 {lab}" +
                   (" (all 6 thinned to ZNF777 depth, 3 seeds)" if "bg5" in key else ""), out)
        fi = Path(src) / f"tornado17_{V}_input.npz"
        if fi.exists():
            zi = np.load(fi); lb = [str(x) for x in zi["labels"]]
            dvs = ["input" in l for l in lb]
            ci = [(zi["chip_in"][i] if dvs[i] else sm(zi["chip_in"][i]), lb[i], DIV if dvs[i] else CHIPC, x2, dvs[i]) for i in range(6)]
            render(bn, nm, ci + [(z["ratio_pool"][i], f"{t}\nlog2 ours/pool", DIV, x2, True) for i, t in enumerate(tfs)],
                   f"fig2_tornado_r17{V}_input", f"Round 17{V}: bulk log2 ChIP/input (ZNF282: CPM, no input); our TF / 78-TF pool, log2", out)
            ca = [(zi["agg_chip_in"][i], lb[i], DIV if dvs[i] else CHIPC, x2, dvs[i]) for i in range(6)]
            for key, lab, suf in (("agg_pool", "ours/pool", "_input_agg"), ("agg_bg5", "ours/other 5", "_input_bg5_agg")):
                render(an, nm, ca + [(z[key][i], f"{t}\nlog2 {lab}", DIV, x2, True) for i, t in enumerate(tfs)],
                       f"fig2_tornado_r17{V}{suf}", f"Round 17{V}, rows averaged (≤ 50 groups per block): bulk log2 ChIP/input (ZNF282 CPM); log2 {lab}", out)
        render(bn, nm, [(z["imp"][i].astype(float), f"{t}\nours (imputed)", IMPC, ["-10 kb", "0", "+10 kb"], False) for i, t in enumerate(tfs)],
               f"fig2_tornado_r17{V}_imputed", f"Round 17{V}, same rows: our imputed (Mdrop5, 1 kb bins; grey = outside mask)", out)
