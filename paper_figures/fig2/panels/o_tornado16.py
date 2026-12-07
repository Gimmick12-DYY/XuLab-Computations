"""Fig 2 round 16 (source downstream/fig2_qc/r16_specific.py; spec round13/SPEC16.md): truly specific ChIP peaks
(no other ChIP called, not HOT, LFC >= 2). Outputs fig2_r16_chip_only_old_vs_new, fig2_tornado_r16_specific,
fig2_tornado_r16_specific_withpromoters (bulk ChIP + our TF minus 78-TF pool), fig2_tornado_r16_specific_imputed."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import style  # noqa: E402

_s = importlib.util.spec_from_file_location("l14", Path(__file__).with_name("l_tornado14.py")); l14 = importlib.util.module_from_spec(_s); _s.loader.exec_module(l14)
sm = lambda A: gaussian_filter1d(A.astype(float), sigma=2, axis=1)


def chip_only(z, out):
    style.use(); tfs = [str(t) for t in z["tfs"]]; fig = style.figure_mm(183, 150)
    for g, (key, ttl, x0) in enumerate((("old", "Round 11 set (padj < 0.05, LFC > 1)", 0.08), ("new", "Specific set (round 16 distal)", 0.55))):
        X6, blk, n = z[f"chip_{key}"], z[f"block_{key}"], z[f"n_{key}"]; edges = np.r_[0, np.cumsum(n)]; w = 0.43 / 6
        for j in range(6):
            X = sm(X6[j]); vmax = float(np.percentile(X[X > 0], 98)) if (X > 0).any() else 1
            axp = fig.add_axes([x0 + j * w + 0.003, 0.78, w - 0.006, 0.1])
            for b in range(6):
                if (blk == b).any():
                    axp.plot(X[blk == b].mean(0), color=l14.BLK[b], lw=0.6)
            axp.set_xticks([]); axp.tick_params(labelsize=4, length=1, pad=1); axp.set_title(f"{tfs[j]}\nChIP", fontsize=5.5, pad=2)
            for s_ in ("top", "right"):
                axp.spines[s_].set_visible(False)
            ax = fig.add_axes([x0 + j * w + 0.003, 0.08, w - 0.006, 0.68])
            ax.imshow(np.clip(X, 0, vmax), aspect="auto", cmap=l14.CHIPC, vmin=0, vmax=vmax, interpolation="nearest", rasterized=True)
            for e in edges[1:-1]:
                ax.axhline(e - .5, color="#1A1A1A", lw=0.4)
            ax.set_yticks([]); ax.set_xticks([0, 39.5, 79], ["-2 kb", "0", "+2 kb"] if j == 0 else ["", "0", ""], fontsize=4)
            if j == 0:
                for b in range(6):
                    if edges[b + 1] > edges[b]:
                        ax.text(-0.1, 1 - (edges[b] + edges[b + 1]) / 2 / edges[-1], f"{tfs[b]}\n(n = {edges[b + 1] - edges[b]:,})",
                                transform=ax.transAxes, ha="right", va="center", fontsize=5, color=l14.BLK[b])
        fig.text(x0 + 0.215, 0.95, ttl, ha="center", fontsize=6.5)
    style.save(fig, out, "fig2_r16_chip_only_old_vs_new", raster_dpi=600)


def main(src, out):
    f = Path(src) / "tornado16_chiponly.npz"
    if f.exists():
        chip_only(np.load(f), out)
    x2 = ["-2 kb", "0", "+2 kb"]
    for V, lab in (("specific", "distal"), ("specific_withpromoters", "promoters kept")):
        f = Path(src) / f"tornado16_{V}.npz"
        if not f.exists():
            continue
        z = np.load(f); tfs = [str(t) for t in z["tfs"]]
        cols = [(sm(z["chip"][i]), f"{t}\nChIP", l14.CHIPC, x2, False) for i, t in enumerate(tfs)] + \
               [(sm(z["ours"][i]), f"{t}\nours − pool", l14.DIV, x2, True) for i, t in enumerate(tfs)]
        l14.render(z, cols, f"fig2_tornado_r16_{V}", f"Round 16 specific ChIP peaks ({lab}; LFC ≥ 2, no other ChIP peak, not HOT): bulk ChIP (grey), our TF − 78-TF pool (CPM)", out)
        if "imp" in z.files:
            cols = [(z["imp"][i].astype(float), f"{t}\nours (imputed)", l14.IMPC, ["-10 kb", "0", "+10 kb"], False) for i, t in enumerate(tfs)]
            l14.render(z, cols, "fig2_tornado_r16_specific_imputed", "Round 16 specific (distal), same rows: our imputed (Mdrop5, 1 kb bins; grey = outside mask)", out)
