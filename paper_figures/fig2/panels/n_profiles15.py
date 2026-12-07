"""Fig 2 round 15 profile grid (source downstream/fig2_qc/r15_distal_boot.py; spec round13/SPEC15.md). Rows = our TF,
columns = distal ChIP-differential block; block-mean (our CPM - 78-TF pool CPM), +-2 kb, 95% bootstrap band; own block
framed; pool score and bootstrap own-first fraction printed. Outputs fig2_profiles_r15_distal(_q1e5)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common import style  # noqa: E402

BLK = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E", "#E6AB02"]


def render(z, name, out):
    style.use(); tfs = [str(t) for t in z["tfs"]]; P, lo, hi, S = z["prof"], z["lo"], z["hi"], z["score"]
    fig = style.figure_mm(183, 170); x = np.linspace(-2, 2, P.shape[2])
    L, B, W, H = 0.11, 0.07, 0.86, 0.80; w, h = W / 6, H / 6
    for i in range(6):
        ymin, ymax = min(lo[i].min(), 0), hi[i].max()
        for b in range(6):
            ax = fig.add_axes([L + b * w + 0.006, B + (5 - i) * h + 0.012, w - 0.012, h - 0.03])
            ax.fill_between(x, lo[i, b], hi[i, b], color=BLK[b], alpha=0.25, lw=0); ax.plot(x, P[i, b], color=BLK[b], lw=0.7)
            ax.axhline(0, color="#9E9E9E", lw=0.3); ax.set_ylim(ymin, ymax * 1.15); ax.set_xlim(-2, 2)
            ax.text(0.03, 0.93, f"{S[i, b]:+.2f}", transform=ax.transAxes, fontsize=4.5, va="top", color="#1A1A1A")
            ax.tick_params(labelsize=4, length=1, pad=1)
            ax.set_xticks([-2, 0, 2]); ax.set_xticklabels(["-2 kb", "0", "+2 kb"] if i == 5 else ["", "", ""])
            if b:
                ax.set_yticklabels([])
            for s_ in ("top", "right"):
                ax.spines[s_].set_visible(False)
            if b == i:
                for s_ in ax.spines.values():
                    s_.set_visible(True); s_.set_linewidth(1.0); s_.set_color("#1A1A1A")
            if i == 0:
                ax.set_title(f"{tfs[b]} ChIP-diff.\n(n = {int(z['n'][b]):,})", fontsize=5.5, color=BLK[b], pad=2)
            if b == 0:
                ax.set_ylabel(f"{tfs[i]} ours − pool\nown first {z['own_first'][i]:.0%}", fontsize=5.5)
    fig.text(0.54, 0.985, f"Distal ChIP-differential peaks (padj < {float(z['cut']):g}, LFC > 1; > 1 kb from TSS, not CpG-island-like): "
             "our TF minus 78-TF pool (CPM), block mean ± 95% bootstrap; number = pool score", ha="center", va="top", fontsize=6)
    style.save(fig, out, name, raster_dpi=600)


def main(src, out):
    for tag in ("", "_q1e5"):
        f = Path(src) / f"profiles15_distal{tag}.npz"
        if f.exists():
            render(np.load(f), f"fig2_profiles_r15_distal{tag}", out)
