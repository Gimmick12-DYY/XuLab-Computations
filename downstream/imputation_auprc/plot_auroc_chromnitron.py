#!/usr/bin/env python
"""ChromBERT-D-style heatmap: per-TF AUROC vs Chromnitron predicted peaks.
Two blocks (genome-wide, TF-specific) x rows (Imputed, Raw, ATAC), TFs sorted by
genome-wide imputed AUROC, with Imputed-minus-Raw and Imputed-minus-ATAC bar tracks."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src, out_png = Path(sys.argv[1]), sys.argv[2]
df = pd.DataFrame([json.loads(p.read_text()) for p in sorted(src.glob("*.json"))])
df = df.sort_values("genome_auroc_imputed", ascending=False).reset_index(drop=True)
df.to_csv(src / "auroc_chromnitron_summary.tsv", sep="\t", index=False)
n = len(df)
ink, muted = "#2b2b2b", "#6b6b6b"
plt.rcParams.update({"font.family": "Arial", "font.size": 10, "text.color": ink,
                     "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink})
cmap = plt.get_cmap("RdYlBu_r"); vmin, vmax = 0.3, 1.0
blocks = [("genome", "Genome-wide (all other bins as negatives)"),
          ("specific", "TF-specific (other TFs' predicted sites as negatives)")]
rows = [("Imputed", "imputed"), ("Raw", "raw"), ("ATAC", "atac")]

fig = plt.figure(figsize=(14, 9.6), facecolor="white")
gs = fig.add_gridspec(6, 2, height_ratios=[2.2, 0.8, 0.8, 2.2, 0.8, 0.8],
                      width_ratios=[n, 0.6], hspace=0.38, wspace=0.03)
for b, (mode, title) in enumerate(blocks):
    ax = fig.add_subplot(gs[3 * b, 0])
    M = np.vstack([df[f"{mode}_auroc_{c}"] for _, c in rows])
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto", interpolation="nearest")
    ax.set_yticks(range(3)); ax.set_yticklabels([r for r, _ in rows]); ax.set_xticks([])
    ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_linewidth(1.2)
    med = {c: np.median(df[f"{mode}_auroc_{c}"]) for _, c in rows}
    ax.set_title(f"{title}   median AUROC: imputed {med['imputed']:.2f}, raw {med['raw']:.2f}, ATAC {med['atac']:.2f}",
                 loc="left", fontsize=10.5, pad=6)
    cax = fig.add_subplot(gs[3 * b, 1]); cax.set_position(cax.get_position().shrunk(0.35, 1))
    cb = fig.colorbar(im, cax=cax, ticks=[0.3, 0.5, 0.75, 1.0]); cb.set_label("AUROC")
    for k, ref in enumerate(["raw", "atac"]):
        bx = fig.add_subplot(gs[3 * b + 1 + k, 0])
        d = (df[f"{mode}_auroc_imputed"] - df[f"{mode}_auroc_{ref}"]).to_numpy()
        bx.bar(range(n), d, width=0.75, color=np.where(d >= 0, "#d6604d", "#4a7ab5"))
        bx.axhline(0, color="#9a9a96", linewidth=0.8)
        bx.set_xlim(-0.5, n - 0.5); bx.set_ylim(-0.5, 0.5); bx.set_yticks([-0.5, 0, 0.5])
        bx.tick_params(axis="y", labelsize=8, colors=muted)
        for s in ("top", "right", "bottom"): bx.spines[s].set_visible(False)
        bx.spines["left"].set_color("#9a9a96")
        lab = "Imputed − Raw" if ref == "raw" else "Imputed − ATAC"
        bx.text(-0.035, 0.5, f"{lab}\n({int((d > 0).sum())}/{n} > 0)", transform=bx.transAxes,
                ha="right", va="center", fontsize=9)
        if b == 1 and k == 1:
            bx.set_xticks(range(n)); bx.set_xticklabels(df.tf, rotation=90, fontsize=8)
            bx.tick_params(axis="x", length=0)
        else:
            bx.set_xticks([])
fig.suptitle("Raw vs imputed vs ATAC, scored against Chromnitron HEK293T predicted peaks (1 kb bins, autosomes)",
             x=0.08, ha="left", y=0.94, fontsize=12)
fig.savefig(out_png, dpi=300, bbox_inches="tight")
print("wrote", out_png)
