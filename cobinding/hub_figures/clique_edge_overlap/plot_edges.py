import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np, pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
plt.rcParams.update({"font.size": 13, "svg.fonttype": "none"})
E = Path(sys.argv[1])
t = pd.read_csv(E / "top_shared_clique_edges.tsv", sep="\t")
s = pd.read_csv(E / "per_tf_edge_overlap_summary.tsv", sep="\t")
k = pd.read_csv(E / "edges_and_regions_by_n_tfs.tsv", sep="\t")
M = pd.read_csv(E / "tf_x_tf_shared_clique_edges.tsv", sep="\t", index_col=0)
BLUE, OR, GR = "#1F4E89", "#D55E00", "#9AA0A8"

# fig 1: edges and regions by number of TFs
fig, ax = plt.subplots(1, 2, figsize=(15, 5.2))
ax[0].bar(k.n_tfs, k.regions, color=GR); ax[0].set_yscale("log"); ax[0].set_title("Clique regions", loc="left")
ax[1].bar(k.n_tfs, k.edges, color=BLUE); ax[1].set_yscale("log"); ax[1].set_title("Clique edges (same two regions)", loc="left")
for a in ax:
    a.set_xlabel("Number of TFs whose cliques contain it"); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("count (log)")
ne = int(k.edges.sum()); sh = int(k.loc[k.n_tfs > 1, "edges"].sum())
nr = int(k.regions.sum()); shr = int(k.loc[k.n_tfs > 1, "regions"].sum())
ax[0].text(0.97, 0.95, f"{shr:,} of {nr:,} regions ({100*shr/nr:.1f}%)\nin ≥2 TFs' cliques", transform=ax[0].transAxes, ha="right", va="top")
ax[1].text(0.97, 0.95, f"{sh:,} of {ne:,} edges ({100*sh/ne:.1f}%)\nin ≥2 TFs' cliques", transform=ax[1].transAxes, ha="right", va="top")
fig.suptitle("How often TFs' cliques reuse the same regions and the same edges (all cliques, blacklist removed)", x=0.01, ha="left", fontweight="bold")
fig.savefig(E / "fig_edges_regions_by_n_tfs.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# fig 2: per-TF share of edges / cliques seen in another TF
s2 = s[(s.cliques >= 20) | (s.tf == "CTCF")].sort_values("pct_cliques_with_shared_edge")
fig, ax = plt.subplots(figsize=(9, 0.26 * len(s2) + 2))
y = np.arange(len(s2))
ax.barh(y + 0.2, s2.pct_cliques_with_shared_edge, 0.4, color=BLUE, label="cliques with ≥1 edge another TF also has")
ax.barh(y - 0.2, s2.pct_edges_shared, 0.4, color=OR, label="clique edges another TF also has")
ax.set_yticks(y, [f"{a} ({b:,})" for a, b in zip(s2.tf, s2.cliques)], fontsize=10)
ax.set_xlabel("% of that TF's cliques / edges"); ax.legend(frameon=False, loc="lower right", fontsize=11)
ax.set_title("Per TF: how much of its clique network other TFs share\n(TFs with ≥20 cliques, plus CTCF; number of cliques in brackets)", loc="left", fontsize=13)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(E / "fig_per_tf_shared_fraction.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# fig 3: TF x TF shared edge counts (descriptive)
keep = s[(s.cliques >= 20) | (s.tf == "CTCF")].tf.tolist()
C = M.loc[keep, keep].astype(float)
off = C.values.copy(); np.fill_diagonal(off, 0)
L = np.log10(off + 1)
order = leaves_list(linkage(pdist(L, "euclidean"), "average"))
names = [keep[i] for i in order]
show = np.log10(C.loc[names, names].values + 1); np.fill_diagonal(show, np.nan)
show[C.loc[names, names].values == 0] = np.nan
fig, ax = plt.subplots(figsize=(15, 14))
im = ax.imshow(show, cmap="Purples", interpolation="nearest"); ax.set_facecolor("#F2F2F2")
n = len(names)
ax.set_xticks(range(n), names, rotation=90, fontsize=9); ax.set_yticks(range(n), names, fontsize=9)
for i in range(n):
    for j in range(n):
        v = C.loc[names[i], names[j]]
        if i != j and v >= 10:
            ax.text(j, i, int(v), ha="center", va="center", fontsize=6, color="white" if v > 40 else "black")
div = make_axes_locatable(ax)
axs = div.append_axes("right", size="7%", pad=0.08, sharey=ax)
axs.barh(range(n), [C.loc[t, t] for t in names], color=GR); axs.set_xscale("log")
axs.tick_params(axis="y", left=False, labelleft=False); axs.set_xlabel("clique\nedges", fontsize=10)
axs.set_xticks([1e2, 1e4]); axs.set_xticklabels(["100", "10k"], fontsize=9); axs.minorticks_off()
CELLS = pd.read_csv(E.parent / "goodex/tf_cell_counts.tsv" if (E.parent / "goodex/tf_cell_counts.tsv").exists() else "../goodex/tf_cell_counts.tsv", sep="\t", header=None, index_col=0)[1]
axc = div.append_axes("right", size="7%", pad=0.08, sharey=ax)
axc.barh(range(n), [CELLS.get(t, np.nan) for t in names], color="#C9A227"); axc.set_xscale("log")
axc.set_xticks([1e3, 1e5]); axc.set_xticklabels(["1k", "100k"], fontsize=9); axc.minorticks_off()
axc.tick_params(axis="y", left=False, labelleft=False); axc.set_xlabel("cells", fontsize=10)
cax = div.append_axes("right", size="2%", pad=0.7)
fig.colorbar(im, cax=cax).set_label("log10 (shared clique edges + 1)")
fig.savefig(E / "fig_tf_x_tf_shared_edges.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# fig 4: distance of shared edges by number of TFs
fig, ax = plt.subplots(figsize=(9, 5))
bins = [(2, 2, "2"), (3, 4, "3–4"), (5, 9, "5–9"), (10, 99, "≥10")]
data = [t[(t.n_tfs >= a) & (t.n_tfs <= b)].distance_kb.values for a, b, _ in bins]
ax.boxplot(data, showfliers=True, patch_artist=True, boxprops=dict(facecolor="#C9D6EA"))
ax.set_yscale("log"); ax.axhline(25, color=OR, ls="--", lw=1)
ax.text(4.45, 27, "25 kb", color=OR, fontsize=10)
ax.set_xticks(range(1, 5), [f"{l}\n(n={len(d)})" for (_, _, l), d in zip(bins, data)])
ax.set_xlabel("Number of TFs sharing the edge"); ax.set_ylabel("edge length (kb, log)")
ax.set_title("Length of shared clique edges", loc="left"); ax.spines[["top", "right"]].set_visible(False)
fig.savefig(E / "fig_shared_edge_length.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)
print("ok", len(t), (t.distance_kb > 25).sum())
