"""Figures for the 12/20/26 linkage summary slides (local deck).

Numbers are the current linkage outcomes (ABC-style rule, all peaks per TF), typed in from the
run summaries; nothing is recomputed here. Arial 7 pt, palette C (observed = ink, null = grey,
red = Hi-C).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

OUT = Path(__file__).resolve().parent
MM = 1 / 25.4
INK, DARK, MID, LIGHT, PALE = "#1A1A1A", "#4D4D4D", "#8C8C8C", "#BDBDBD", "#E3E3E3"
HIC = "#B83A2E"

for f in Path("/System/Library/Fonts/Supplemental").glob("Arial*.ttf"):
    font_manager.fontManager.addfont(str(f))
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial"], "font.size": 7,
    "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "svg.fonttype": "none", "pdf.fonttype": 42, "axes.linewidth": 0.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


# 1. precision vs matched random, four inputs
labels = ["ChIP-seq\n19 TFs", "Ours q<0.05\nsame 19 TFs", "Ours\n77 TFs", "Imputed\n76 TFs"]
prec = [3.11, 2.25, 3.15, 2.73]
rand = [2.81, 2.23, 3.16, 2.73]
ratio = ["1.11", "1.01", "1.00", "1.00"]
fig, ax = plt.subplots(figsize=(62 * MM, 42 * MM))
x = np.arange(4)
w = 0.36
ax.bar(x - w / 2, prec, w, color=INK, label="Observed")
ax.bar(x + w / 2, rand, w, color=LIGHT, label="Matched random")
for i, r in enumerate(ratio):
    ax.text(x[i], max(prec[i], rand[i]) + 0.12, f"{r}\u00d7", ha="center", va="bottom",
            fontweight="bold" if i == 0 else "normal", color=INK if i == 0 else DARK)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Precision (%)")
ax.set_ylim(0, 4)
ax.legend(loc="upper left", bbox_to_anchor=(0, 1.12), ncol=2, handlelength=1, columnspacing=1)
save(fig, "fig_precision_vs_random")

# 2. distance term added to contact: 2019 paper vs ABC code v1.1.2, and our 1.5x requirement
gamma = 1.024238616787792          # ABC default power-law exponent (hic_gamma)
d = np.logspace(np.log10(5e3), np.log10(1e6), 200)
pl = lambda z: np.power(z, -gamma)
ref = pl(1e6)
fig, ax = plt.subplots(figsize=(62 * MM, 40 * MM))
ax.axvspan(5e3, 1e5, color=PALE, lw=0, zorder=0)
ax.text(2.2e4, 0.42, "our 100 kb window", ha="center", va="center", color=DARK, fontsize=6)
ax.plot(d, pl(d) / ref, color=INK, lw=1.0, label="ABC code v1.1.2: adds the contact expected\nat the pair's own distance")
ax.plot(d, np.ones_like(d), color=MID, lw=1.0, ls="--", label="ABC 2019 paper: adds the contact\nexpected at 1 Mb, for every pair")
r50 = pl(5e4) / ref
ax.annotate("", xy=(5e4, r50), xytext=(5e4, 1.0),
            arrowprops=dict(arrowstyle="<->", lw=0.5, color=DARK, shrinkA=0, shrinkB=0))
ax.text(4.4e4, np.sqrt(r50), f"~{r50:.0f}\u00d7\nat 50 kb", va="center", ha="right", color=INK, fontsize=6)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(5e3, 1e6)
ax.set_ylim(0.3, 400)
ax.set_xticks([1e4, 1e5, 1e6])
ax.set_xticklabels(["10 kb", "100 kb", "1 Mb"])
ax.set_xlabel("Distance, peak to gene start")
ax.set_ylabel("Distance term added to contact\n(\u00d7 contact expected at 1 Mb)")
ax.legend(loc="upper left", bbox_to_anchor=(0, -0.28), handlelength=2.2, labelspacing=0.8)
save(fig, "fig_abc_distance_term")

# 3. links > 20 kb on a called Hi-C loop: observed vs peaks moved to random positions at the same distance
labels = ["ChIP-seq\n19 TFs", "Ours q<0.05\nsame 19 TFs", "Ours\n77 TFs"]
obs = [8.7, 6.7, 7.0]
rnd = [6.1, 5.8, 5.9]
fig, ax = plt.subplots(figsize=(52 * MM, 42 * MM))
x = np.arange(3)
ax.bar(x - w / 2, obs, w, color=INK, label="ABC links")
ax.bar(x + w / 2, rnd, w, color=LIGHT, label="Peaks moved to random\npositions, same distance")
for i in range(3):
    ax.text(x[i], max(obs[i], rnd[i]) + 0.25, ["1.42\u00d7", "~1.16\u00d7", "~1.19\u00d7"][i], ha="center", va="bottom",
            fontweight="bold" if i == 0 else "normal", color=INK if i == 0 else DARK)
ax.set_xticks(x)
ax.set_xticklabels(labels)
ax.set_ylabel("Links > 20 kb on a called loop (%)")
ax.set_ylim(0, 11)
ax.legend(loc="upper right", bbox_to_anchor=(1.05, 1.12), handlelength=1)
save(fig, "fig_links_on_loops")
print("done")
