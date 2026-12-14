# m79 (SPEC.md): draft network figure.
import numpy as np, pandas as pd, networkx as nx, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
B = "/work/users/d/y/dyy12/XuLab/regulatome/m79_tf_network_overview"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True); E = pd.read_csv(f"{B}/out/edges_figure.tsv", sep="\t"); N = pd.read_csv(f"{B}/out/nodes.tsv", sep="\t").set_index("TF")
G = nx.DiGraph(); use = sorted(set(E.source) | set(E.target)); G.add_nodes_from(use); G.add_edges_from(zip(E.source, E.target)); print("TFs without an edge, not drawn:", sorted(set(N.index) - set(use)))
p = nx.spring_layout(G.to_undirected(), k=2.6 / np.sqrt(len(G)), iterations=600, seed=20261214); XY = np.array([p[n] for n in use]); XY = XY - np.median(XY, 0)
th = np.arctan2(XY[:, 1], XY[:, 0]); rk = np.hypot(*XY.T).argsort().argsort(); XY = (np.sqrt((rk + .5) / len(XY))[:, None] * np.c_[np.cos(th), np.sin(th)]) * [1.55, 1]  # keep the angle and the order of distance, fill the panel evenly
for _ in range(1500):  # push overlapping nodes apart
    d = XY[:, None] - XY[None]; r = np.hypot(d[..., 0] / 1.35, d[..., 1]) + np.eye(len(XY)); f = np.clip(.185 - r, 0, None); np.fill_diagonal(f, 0); XY += (d / r[..., None] * f[..., None]).sum(1) * .2; XY = np.clip(XY, [-1.6, -1], [1.6, 1])
p = dict(zip(use, XY)); COL = {"up": "#C8553D", "down": "#3B6FB6"}; out = N.out_degree_figure
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42})
for mode, (w, h, fs, sc) in {"slide": (13.33, 7.5, 12, 1.0), "paper": (7.2, 4.05, 6, .54)}.items():
    f = plt.figure(figsize=(w, h)); a = f.add_axes([.005, .01, .83, .98]); area = lambda t: (80 + 1000 * out.get(t, 0) / out.max()) * sc ** 2
    for r in E.assign(o=E.call.isin(COL)).sort_values("o").itertuples():
        c = COL.get(r.call, "#BDBDBD"); ch = r.o; x, y = np.array(p[r.source]), np.array(p[r.target]); a.add_patch(FancyArrowPatch(x, y, connectionstyle="arc3,rad=.12", arrowstyle="-|>", mutation_scale=11 * sc, color=c, lw=(1.7 if ch else .7) * sc, shrinkA=np.sqrt(area(r.source)) / 2, shrinkB=np.sqrt(area(r.target)) / 2 + 1, zorder=2 if ch else 1, alpha=1 if ch else .8))
        d = y - x; mid = (x + y) / 2 + .06 * np.array([d[1], -d[0]]); st = dict(marker="*", s=95, c=c, lw=0) if ch else dict(marker="o", s=9, c="#777777", lw=0) if r.call == "not changed" else dict(marker="o", s=15, c="white", edgecolors="#777777", lw=.8 * sc); st["s"] *= sc ** 2; a.scatter(*mid, zorder=3, **st)
    for sh, k in (("o", False), ("^", True)): q = [t for t in use if bool(N.broad[t]) == k]; a.scatter(*np.array([p[t] for t in q]).T, s=[area(t) for t in q], marker=sh, c="#E9C48A", edgecolors="#7A5A1E", linewidths=1.1 * sc, zorder=4)
    for t in use: a.text(*p[t], t, fontsize=fs, ha="center", va="center", zorder=5, path_effects=[pe.withStroke(linewidth=2.4 * sc, foreground="white", alpha=.8)])
    a.set_xlim(XY[:, 0].min() - .1, XY[:, 0].max() + .1); a.set_ylim(XY[:, 1].min() - .09, XY[:, 1].max() + .09); a.axis("off"); L = lambda m, c, lb, s, ec=None, ls="none": Line2D([], [], marker=m, color=c, markerfacecolor=c if ec is None else "white" if ec == "open" else c, markeredgecolor=("#777777" if ec == "open" else ec or c), markersize=s, linestyle=ls, label=lb)
    mx = int(out.max()); dg = [0, max(1, round(mx / 2)), mx]; S = dict(loc="upper left", frameon=False, fontsize=fs * 1.1, title_fontsize=fs * 1.25, alignment="left", handletextpad=.8)
    ls = [([L("o", "#E9C48A", str(v), np.sqrt(80 + 1000 * v / mx) * sc, "#7A5A1E") for v in dg], "Node out-degree", .97, 1.9), ([L("o", "#E9C48A", "TF", 13 * sc, "#7A5A1E"), L("^", "#E9C48A", "Broad TF", 13 * sc, "#7A5A1E")], "Node shape", .70, .7), ([Line2D([], [], color="#C8553D", lw=2 * sc, marker="*", ms=12 * sc, label="Target goes up"), Line2D([], [], color="#3B6FB6", lw=2 * sc, marker="*", ms=12 * sc, label="Target goes down"), L("o", "#777777", "Not changed", 4 * sc), L("o", "white", "Not tested", 5.5 * sc, "open")], "Edge, TF knockdown", .56, .7)]
    for hd, ti, y, sp in ls: f.add_artist(f.legend(handles=hd, title=ti, bbox_to_anchor=(.838, y), labelspacing=sp, **S))
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/tf_network_overview_{mode}.{e}", dpi=200 if mode == "slide" else 600)
    plt.close(f)
print("done")
