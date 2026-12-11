"""Fig 2 round 13 tornado plots (sources downstream/fig2_qc/r13a_chip_q1e5.py, r13b_ourdiff.py; spec round13/SPEC.md).
Same style as j_tornado.py: rows in blocks, each column on its own scale (0 to 98th percentile of nonzero values),
Gaussian sigma 100 bp along x for 50 bp tracks (no row smoothing), mean profile per block above each column.
Outputs: fig2_tornado_chipdeseq2_q1e5 (+_imputed), fig2_tornado_ourdiff_raw, fig2_tornado_ourdiff_imputed."""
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
BLK = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]


def tornado(z, cols, name, title, out):
    style.use()
    blk = z["block"]; names = [str(b) for b in z["block_names"]]; n = len(cols)
    edges = np.r_[0, np.cumsum(z["block_n"])]
    fig = style.figure_mm(183, 200); L = 0.12; w = (0.99 - L) / n
    for j, (X, ttl, cm, xt) in enumerate(cols):
        nz = X[np.isfinite(X) & (X > 0)]; vmax = float(np.percentile(nz, 98)) if len(nz) else 1.0
        axp = fig.add_axes([L + j * w + 0.004, 0.80, w - 0.008, 0.09]); x = np.arange(X.shape[1])
        for b in range(6):
            if (blk == b).any():
                axp.plot(x, np.nanmean(X[blk == b], 0), color=BLK[b], lw=0.6)
        axp.set_xticks([]); axp.tick_params(labelsize=4.5, length=1, pad=1); axp.set_title(ttl, fontsize=6, pad=2)
        for s_ in ("top", "right"):
            axp.spines[s_].set_visible(False)
        ax = fig.add_axes([L + j * w + 0.004, 0.10, w - 0.008, 0.68])
        cmc = cm.copy(); cmc.set_bad("#D9D9D9")
        im = ax.imshow(np.ma.masked_invalid(np.clip(X, 0, vmax)), aspect="auto", cmap=cmc, vmin=0, vmax=vmax, interpolation="nearest", rasterized=True)
        for e in edges[1:-1]:
            ax.axhline(e - .5, color="#1A1A1A", lw=0.4)
        ax.set_yticks([]); ax.set_xticks([0, (X.shape[1] - 1) / 2, X.shape[1] - 1], xt if j == 0 or xt[0] != cols[j - 1][3][0] else ["", "0", ""], fontsize=4.5)
        ax.tick_params(axis="x", length=1, pad=1)
        if j == 0:  # labels pushed apart (min gap 0.045 axes units) with leader lines, so small blocks do not overlap
            bs = [b for b in range(6) if edges[b + 1] > edges[b]]
            ys = [1 - (edges[b] + edges[b + 1]) / 2 / edges[-1] for b in bs]; lab_y = list(ys)
            for k in range(1, len(lab_y)):
                lab_y[k] = min(lab_y[k], lab_y[k - 1] - 0.045)
            shift = max(0.0, 0.02 - lab_y[-1]) if lab_y else 0.0
            lab_y = [y + shift for y in lab_y]
            for k in range(len(lab_y) - 2, -1, -1):
                lab_y[k] = max(lab_y[k], lab_y[k + 1] + 0.045)
            for b, y0, y1 in zip(bs, ys, lab_y):
                ax.text(-0.16, y1, f"{names[b]}\n(n = {edges[b + 1] - edges[b]:,})", transform=ax.transAxes, ha="right", va="center", fontsize=5.5, color=BLK[b])
                if abs(y1 - y0) > 1e-3:
                    ax.annotate("", xy=(-0.01, y0), xytext=(-0.15, y1), xycoords="axes fraction", textcoords="axes fraction",
                                arrowprops=dict(arrowstyle="-", lw=0.3, color=BLK[b]), annotation_clip=False)
        cax = ax.inset_axes([0.1, -0.07, 0.8, 0.012]); cb = fig.colorbar(im, cax=cax, orientation="horizontal")
        cb.outline.set_linewidth(0.3); cb.set_ticks([0, vmax]); cb.set_ticklabels(["0", f"{vmax:.2g}"]); cb.ax.tick_params(labelsize=4.5, length=1, pad=1)
    fig.text(0.55, 0.955, title, ha="center", va="top", fontsize=7)
    style.save(fig, out, name, raster_dpi=600)


def main(src, out):
    sm = lambda A: gaussian_filter1d(A.astype(float), sigma=2, axis=1)
    f = Path(src) / "tornado13_chipq1e5.npz"
    if f.exists():
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]; x2 = ["-2 kb", "0", "+2 kb"]
        cols = [(sm(z["chip"][i]), f"{t}\nChIP", CHIPC, x2) for i, t in enumerate(tfs)] + [(sm(z["raw"][i]), f"{t}\nours (raw)", OURC, x2) for i, t in enumerate(tfs)]
        tornado(z, cols, "fig2_tornado_chipdeseq2_q1e5", "ChIP-differential peaks, stricter cutoff (DESeq2 padj < 1e-5, LFC > 1), summit ±2 kb: bulk ChIP (grey), our raw (red), CPM", out)
        cols = [(z["imp"][i].astype(float), f"{t}\nours (imputed)", IMPC, ["-10 kb", "0", "+10 kb"]) for i, t in enumerate(tfs)]
        tornado(z, cols, "fig2_tornado_chipdeseq2_q1e5_imputed", "Same rows (padj < 1e-5): our imputed (Mdrop5, native 1 kb bins, ±10 kb; grey = outside mask)", out)
    f = Path(src) / "tornado13_ourdiff_raw.npz"
    if f.exists():
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]; x2 = ["-2 kb", "0", "+2 kb"]
        cols = [(sm(z["chip"][i]), f"{t}\nChIP", CHIPC, x2) for i, t in enumerate(tfs)] + [(sm(z["raw"][i]), f"{t}\nours (raw)", OURC, x2) for i, t in enumerate(tfs)]
        tornado(z, cols, "fig2_tornado_ourdiff_raw", "Sites differential in OUR raw data (one TF vs the other 5, BH q < 0.05, FC > 2), ±2 kb: bulk ChIP (grey), our raw (red)", out)
    for tag, lab in (("", "summit ±250 bp sites"), ("_2kb", "2 kb windows")):
        f = Path(src) / f"tornado13_ourdiff_raw_fulldepth{tag}.npz"
        if f.exists():
            z = np.load(f); tfs = [str(t) for t in z["tfs"]]; x2 = ["-2 kb", "0", "+2 kb"]
            cols = [(sm(z["chip"][i]), f"{t}\nChIP", CHIPC, x2) for i, t in enumerate(tfs)] + [(sm(z["raw"][i]), f"{t}\nours (raw)", OURC, x2) for i, t in enumerate(tfs)]
            tornado(z, cols, f"fig2_tornado_ourdiff_raw_fulldepth{tag}", f"Differential in OUR raw data at full depth ({lab}; one TF vs other 5, BH q < 0.05, FC > 2): bulk ChIP (grey), our raw (red)", out)
    f = Path(src) / "tornado13_ourdiff_imputed.npz"
    if f.exists():
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]
        cols = [(gaussian_filter1d(z["chip"][i].astype(float), 1, axis=1), f"{t}\nChIP", CHIPC, ["-5 kb", "0", "+5 kb"]) for i, t in enumerate(tfs)] + \
               [(z["imp"][i].astype(float), f"{t}\nours (imputed)", IMPC, ["-10 kb", "0", "+10 kb"]) for i, t in enumerate(tfs)]
        tornado(z, cols, "fig2_tornado_ourdiff_imputed", "1 kb bins differential in OUR imputed data (Mdrop5; one TF vs the other 5, BH q < 0.05, FC > 2): bulk ChIP ±5 kb (grey), our imputed ±10 kb (blue)", out)
