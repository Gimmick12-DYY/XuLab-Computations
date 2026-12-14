# m79 amendment 2 (SPEC.md): draft TF to gene network, top 10 linked genes per TF.
import numpy as np, pandas as pd, networkx as nx, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patheffects as pe
from matplotlib.lines import Line2D
from matplotlib.collections import LineCollection
B = "/work/users/d/y/dyy12/XuLab/regulatome/m79_tf_network_overview"; E = pd.read_csv(f"{B}/out/tf_gene_edges_K25.tsv", sep="\t", keep_default_na=False); E = E[E["rank"].astype(int) <= 10]; T = pd.read_csv(f"{B}/out/tf_gene_tfs.tsv", sep="\t").set_index("TF"); GT = pd.read_csv(f"{B}/out/tf_gene_genes.tsv", sep="\t").set_index("gene")
tn = sorted(E.TF.unique()); gn = sorted(E.gene.unique()); G = nx.Graph(); G.add_nodes_from(["T:" + t for t in tn] + ["G:" + g for g in gn]); G.add_edges_from(zip("T:" + E.TF, "G:" + E.gene)); nodes = list(G); sp_ = nx.spring_layout(G, k=2.2 / np.sqrt(len(G)), iterations=400, seed=20261214); X = np.array([sp_[v] for v in nodes]); X -= np.median(X, 0); th = np.arctan2(X[:, 1], X[:, 0]); rk = np.hypot(*X.T).argsort().argsort(); X = np.sqrt((rk + .5) / len(X))[:, None] * np.c_[np.cos(th), np.sin(th)] * [1.6, 1]
changed = set(E.gene[E.call.isin(["u", "d"])]); k10 = E.gene.value_counts(); lab = [g for g in gn if k10[g] >= 3 or g in changed]; isT = np.array([v[0] == "T" for v in nodes]); isL = np.array([v[0] == "G" and v[2:] in set(lab) for v in nodes]); need = np.where(isT, .075, np.where(isL, .05, .018))
for _ in range(500):  # push labelled nodes apart
    d = X[:, None] - X[None]; r = np.hypot(d[..., 0] / 1.7, d[..., 1]) + np.eye(len(X)); f = np.clip(need[:, None] + need[None] - r, 0, None); np.fill_diagonal(f, 0); X = np.clip(X + (d / r[..., None] * f[..., None]).sum(1) * .12, [-1.66, -1.02], [1.66, 1.02])
p = dict(zip(nodes, X)); COL = {"u": "#C8553D", "d": "#3B6FB6", "n": "#BDBDBD", "x": "#D5D5D5"}; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42}); print(len(tn), "TFs", len(gn), "genes", len(E), "edges; gene names shown", len(lab))
for mode, (w, h, fs, sc) in {"slide": (13.33, 7.5, 9, 1.), "paper": (7.2, 4.05, 5, .54)}.items():
    f = plt.figure(figsize=(w, h)); a = f.add_axes([.005, .01, .84, .98]); ar = lambda t: (70 + 520 * T.linked_genes[t] / T.linked_genes.max()) * sc ** 2; ag = lambda g: (5 + 45 * GT.n_TFs_all_links[g] / 79) * sc ** 2
    for c in "xnud": q = E[E.call == c]; a.add_collection(LineCollection([[p["T:" + t], p["G:" + g]] for t, g in zip(q.TF, q.gene)], colors=COL[c], linewidths=(1.7 if c in "ud" else .55) * sc, linestyles="dashed" if c == "x" else "solid", zorder=2 if c in "ud" else 1))
    a.scatter(*np.array([p["G:" + g] for g in gn]).T, s=[ag(g) for g in gn], c="#9A9A9A", lw=0, zorder=3)
    for m, b in (("o", 0), ("^", 1)): q = [t for t in tn if T.broad[t] == b]; a.scatter(*np.array([p["T:" + t] for t in q]).T, s=[ar(t) for t in q], marker=m, c="#D98C1F", edgecolors="white", linewidths=.8 * sc, zorder=4)
    H = [pe.withStroke(linewidth=1.8 * sc, foreground="white", alpha=.85)]
    for t in tn: a.text(*p["T:" + t], t, fontsize=fs, ha="center", va="center", zorder=6, path_effects=H)
    for g in lab: a.text(p["G:" + g][0], p["G:" + g][1] + .012, g, fontsize=fs * .72, ha="center", va="bottom", style="italic", color="#555555", zorder=5, path_effects=H)
    a.set_xlim(-1.74, 1.74); a.set_ylim(-1.06, 1.06); a.axis("off"); M = lambda m, c, l, s: Line2D([], [], marker=m, color=c, ls="none", ms=s, mew=0, label=l); S = dict(loc="upper left", frameon=False, fontsize=fs * 1.25, title_fontsize=fs * 1.4, alignment="left", handletextpad=.7)
    for hd, ti, y, ls in (([M("o", "#D98C1F", f"{v:,}", np.sqrt(70 + 520 * v / T.linked_genes.max()) * sc) for v in (1000, 5000, 10000)], "TF, linked genes", .97, .9), ([M("^", "#D98C1F", "Broad TF", 11 * sc)], None, .755, .5), ([M("o", "#9A9A9A", str(v), np.sqrt(5 + 45 * v / 79) * sc) for v in (5, 30, 60)], "Gene, linked TFs", .68, .5), ([Line2D([], [], color=COL["u"], lw=2 * sc, label="Goes up"), Line2D([], [], color=COL["d"], lw=2 * sc, label="Goes down"), Line2D([], [], color=COL["n"], lw=1.2 * sc, label="Not changed"), Line2D([], [], color="#BBBBBB", lw=1.2 * sc, ls="--", label="Not tested")], "Gene after\nTF knockdown", .48, .5)): f.add_artist(f.legend(handles=hd, title=ti, bbox_to_anchor=(.848, y), labelspacing=ls, **S))
    for e in ("png", "pdf", "svg"): f.savefig(f"{B}/plots/tf_gene_network_K10_{mode}.{e}", dpi=200 if mode == "slide" else 600)
    plt.close(f)
print("done")
