#!/usr/bin/env python
"""Per-TF AUPRC heatmap (Imputed / Raw / ATAC mask) + Imputed-minus delta bars."""
import sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

tsv, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(tsv, sep="\t").sort_values("auprc_imputed", ascending=False)
labels = [t + (" (K562)" if t == "NFYA" else "") for t in df.tf]
rows = [("Imputed", "auprc_imputed"), ("Raw", "auprc_raw"), ("ATAC mask", "auprc_atac")]
M = df[[c for _, c in rows]].to_numpy().T
cmap = plt.get_cmap("RdYlBu_r")
ink, muted = "#2b2b2b", "#6b6b6b"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "text.color": ink,
                     "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": ink})

n = len(df)
fig = plt.figure(figsize=(1.0 * n + 2.6, 5.6), facecolor="white")
gs = fig.add_gridspec(3, 2, height_ratios=[3, 1.25, 1.25], width_ratios=[n, 0.25],
                      hspace=0.12, wspace=0.05)
ax = fig.add_subplot(gs[0, 0]); cax = fig.add_subplot(gs[0, 1])
vmax = max(0.05, np.ceil(M.max() * 20) / 20)
im = ax.imshow(M, cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
for i in range(M.shape[0]):
    for j in range(n):
        v = M[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                color=ink)
ax.set_xticks(np.arange(n + 1) - 0.5, minor=True); ax.set_yticks(np.arange(4) - 0.5, minor=True)
ax.grid(which="minor", color="white", linewidth=2); ax.tick_params(which="minor", length=0)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r for r, _ in rows])
ax.set_xticks([]); ax.tick_params(length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("AUPRC vs bulk ChIP peaks, genome-wide 1 kb bins", loc="left", fontsize=11, pad=8)
cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.set_label("AUPRC")

d1 = (df.auprc_imputed - df.auprc_raw).to_numpy()
d2 = (df.auprc_imputed - df.auprc_atac).to_numpy()
lim = max(np.abs(np.r_[d1, d2]).max() * 1.25, 0.02)
for k, (d, name) in enumerate([(d1, "Imputed − Raw"), (d2, "Imputed − ATAC")]):
    b = fig.add_subplot(gs[1 + k, 0]); b.set_xlim(-0.5, n - 0.5)
    cols = np.where(d >= 0, "#d6604d", "#4a7ab5")
    b.bar(range(n), d, width=0.6, color=cols)
    b.axhline(0, color="#9a9a96", linewidth=0.8)
    for j, v in enumerate(d):
        b.text(j, v + (lim * 0.06 if v >= 0 else -lim * 0.06), f"{v:+.2f}", ha="center",
               va="bottom" if v >= 0 else "top", fontsize=8.5, color=ink)
    b.set_ylim(-lim, lim); b.set_ylabel(name, rotation=0, ha="right", va="center")
    b.yaxis.set_label_coords(-0.01, 0.5)
    b.set_yticks([]); [b.spines[s].set_visible(False) for s in b.spines]
    b.tick_params(length=0)
    if k == 1:
        b.set_xticks(range(n)); b.set_xticklabels(labels, color=ink)
    else:
        b.set_xticks([])
fig.text(0.01, -0.03, "Random baseline = fraction of bins in peaks: "
         + ", ".join(f"{t} {p:.3f}" for t, p in zip(df.tf, df.prevalence)),
         fontsize=7.5, color=muted)
fig.savefig(out, dpi=300, bbox_inches="tight")
print("wrote", out)
