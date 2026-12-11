"""S3A: Jaccard overlap of clique regions between TFs (shared regions / union), with clique-region and cell-count side bars."""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
R = pd.read_csv("edges2/tf_x_tf_shared_clique_regions.tsv", sep="\t", index_col=0)
cells = pd.read_csv("../goodex/tf_cell_counts.tsv", sep="\t", header=None, index_col=0)[1]
n_reg = pd.Series(np.diag(R.values), index=R.index)
keep = [t for t in R.index if n_reg[t] >= 50 or t == "CTCF"]
R = R.loc[keep, keep]; n_reg = n_reg[keep]
J = R.values / (n_reg.values[:, None] + n_reg.values[None, :] - R.values)
np.fill_diagonal(J, 1.0)
J = pd.DataFrame(J, index=keep, columns=keep)
F = J.values.copy(); np.fill_diagonal(F, np.nan); F = np.where(np.isnan(F), np.nanmax(F), F)
Z = linkage(F, "ward")                       # Ward clustering of the TFs' Jaccard profiles
order = leaves_list(Z)
from scipy.cluster.hierarchy import fcluster
lab = fcluster(Z, 4, "maxclust")[order]
names = [keep[i] for i in order]
blocks, s0 = [], 0
for k in range(1, len(lab) + 1):
    if k == len(lab) or lab[k] != lab[s0]:
        blocks.append((s0, k)); s0 = k
show = J.loc[names, names].values.copy(); np.fill_diagonal(show, np.nan)
show[R.loc[names, names].values == 0] = np.nan
vmax = np.nanpercentile(show, 99)
fig, ax = plt.subplots(figsize=(16, 15))
im = ax.imshow(show, cmap="Reds", vmin=0, vmax=vmax, interpolation="nearest"); ax.set_facecolor("#F2F2F2")
n = len(names)
ax.set_xticks(range(n), names, rotation=90, fontsize=9); ax.set_yticks(range(n), names, fontsize=9)
from matplotlib.patches import Rectangle
Jn = J.loc[names, names].values.copy(); np.fill_diagonal(Jn, np.nan)
glob = np.nanmedian(Jn)
mods = [(a0, a1) for a0, a1 in blocks if a1 - a0 >= 3 and np.nanmean(Jn[a0:a1, a0:a1]) > 2 * glob]
for m, (a0, a1) in enumerate(mods, 1):
    ax.add_patch(Rectangle((a0 - .5, a0 - .5), a1 - a0, a1 - a0, fill=False, lw=2.2, ec="#111"))
    ax.text(a1 - .5 + 0.3, a0 - .5, f"B{m}", fontsize=13, fontweight="bold", va="top", ha="left")
open("edges2/jaccard_blocks.txt", "w").write("\n".join(f"B{m} (mean J {np.nanmean(Jn[a0:a1, a0:a1]):.3f}): " + ", ".join(names[a0:a1]) for m, (a0, a1) in enumerate(mods, 1)) + f"\nall pairs median J {glob:.4f}\n")
div = make_axes_locatable(ax)
a1 = div.append_axes("right", size="7%", pad=0.08, sharey=ax)
a1.barh(range(n), [n_reg[t] for t in names], color="#7C8693"); a1.set_xscale("log")
a1.set_xticks([1e2, 1e4]); a1.set_xticklabels(["100", "10k"], fontsize=9); a1.minorticks_off()
a1.tick_params(axis="y", left=False, labelleft=False); a1.set_xlabel("clique\nregions", fontsize=10)
a2 = div.append_axes("right", size="7%", pad=0.08, sharey=ax)
a2.barh(range(n), [cells.get(t, np.nan) for t in names], color="#C9A227"); a2.set_xscale("log")
a2.set_xticks([1e3, 1e5]); a2.set_xticklabels(["1k", "100k"], fontsize=9); a2.minorticks_off()
a2.tick_params(axis="y", left=False, labelleft=False); a2.set_xlabel("cells", fontsize=10)
cax = div.append_axes("right", size="2%", pad=0.7)
fig.colorbar(im, cax=cax).set_label("Jaccard index of clique regions (shared / union)")
fig.savefig("edges2/fig_tf_x_tf_jaccard_regions.png", dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig("edges2/fig_tf_x_tf_jaccard_regions.svg", bbox_inches="tight", facecolor="white")
J.loc[names, names].to_csv("edges2/tf_x_tf_jaccard_regions.tsv", sep="\t")
off = J.where(~np.eye(len(J), dtype=bool)).stack()
top = off[off.index.get_level_values(0) < off.index.get_level_values(1)].sort_values(ascending=False)
print(len(names), "TFs; median J", round(off.median(), 4), "max", round(off.max(), 3)); print(top.head(12).round(3).to_string())
