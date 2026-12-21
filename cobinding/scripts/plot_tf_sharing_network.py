#!/usr/bin/env python3
"""fig7: TF network of excess clique-region sharing, with STRING protein interactions overlaid.

Edge drawn when two TFs share >= --min-shared clique regions, at >= --min-ratio x the
accessibility-matched null, with p <= --max-p. STRING (v12.5, combined score >= 0.4)
edges between the same TFs are drawn green; STRING-only pairs are thin dashed lines.
Node size = number of clique regions; colour = community (greedy modularity on excess edges).
"""
from __future__ import annotations

import argparse
import textwrap
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 13, "svg.fonttype": "none"})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hub-dir", type=Path, required=True)
    ap.add_argument("--string-map", type=Path, required=True)
    ap.add_argument("--string-net", type=Path, required=True)
    ap.add_argument("--min-shared", type=int, default=5)
    ap.add_argument("--min-ratio", type=float, default=3.0)
    ap.add_argument("--max-p", type=float, default=0.01)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    pt = pd.read_csv(a.hub_dir / "tf_pair_shared_regions.tsv", sep="\t")
    hr = pd.read_csv(a.hub_dir / "hub_regions.tsv", sep="\t")
    size = Counter(t for s in hr.tfs for t in s.split(","))
    smap = pd.read_csv(a.string_map, sep="\t")
    to_tf = dict(zip(smap.preferredName, smap["query"]))
    sn = pd.read_csv(a.string_net, sep="\t")
    string_pairs = {}
    for r in sn.itertuples():
        x, y = to_tf.get(r.preferredName_A), to_tf.get(r.preferredName_B)
        if x and y and x != y:
            string_pairs[frozenset((x, y))] = float(r.score)

    sel = pt[(pt.shared_clique_regions >= a.min_shared) & (pt.obs_over_expected >= a.min_ratio) & (pt.p <= a.max_p)]
    G = nx.Graph()
    G.add_nodes_from(size)
    for r in sel.itertuples():
        G.add_edge(r.tf1, r.tf2, w=np.log2(r.obs_over_expected), n=r.shared_clique_regions)
    iso = [n for n in G if G.degree(n) == 0]
    # STRING-only pairs among connected TFs, for context
    H = G.copy()
    H.remove_nodes_from(iso)
    comms = nx.algorithms.community.greedy_modularity_communities(H, weight="w")
    cmap = plt.get_cmap("tab10")
    col = {n: cmap(i % 10) for i, c in enumerate(comms) for n in c}
    # lay out each connected component on its own, then place components side by side
    pos, xoff = {}, 0.0
    for comp in sorted(nx.connected_components(H), key=len, reverse=True):
        sub = H.subgraph(comp)
        p = nx.kamada_kawai_layout(sub) if len(sub) > 2 else nx.spring_layout(sub, seed=7)
        xy = np.array(list(p.values()))
        xy = (xy - xy.mean(0)) / (np.abs(xy - xy.mean(0)).max() + 1e-9) * (np.sqrt(len(sub)) / 2.5)
        w = xy[:, 0].max() - xy[:, 0].min()
        for n_, v in zip(p, xy):
            pos[n_] = (v[0] - xy[:, 0].min() + xoff, v[1])
        xoff += w + 0.6

    fig, ax = plt.subplots(figsize=(15, 13))
    both, only = [], []
    for u, v, d in H.edges(data=True):
        (both if frozenset((u, v)) in string_pairs else only).append((u, v, d))
    so = [(u, v) for p in string_pairs for u, v in [tuple(p)] if u in H and v in H and not H.has_edge(u, v)]
    nx.draw_networkx_edges(H, pos, edgelist=[(u, v) for u, v, _ in only], edge_color="#9AA0A8",
                           width=[0.6 + 0.6 * d["w"] for _, _, d in only], alpha=0.75, ax=ax)
    nx.draw_networkx_edges(H, pos, edgelist=[(u, v) for u, v, _ in both], edge_color="#1B7F3B",
                           width=[1.5 + 1.0 * d["w"] for _, _, d in both], alpha=0.95, ax=ax)
    ns = [80 + 22 * np.sqrt(size[n]) for n in H]
    nx.draw_networkx_nodes(H, pos, node_size=ns, node_color=[col[n] for n in H], edgecolors="#222",
                           linewidths=1.0, ax=ax)
    for n_, (x_, y_) in pos.items():
        ax.text(x_, y_ + 0.06, n_, ha="center", va="bottom", fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.7))
    ax.axis("off")
    handles = [Line2D([0], [0], color="#9AA0A8", lw=2, label="excess shared clique regions"),
               Line2D([0], [0], color="#1B7F3B", lw=3.5, label="excess sharing + known STRING interaction"),
               ]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=12)
    ax.set_title(f"TF network from shared co-accessibility clique regions\n"
                 f"edges: ≥{a.min_shared} shared regions, ≥{a.min_ratio:g}× accessibility-matched null, p ≤ {a.max_p:g}; "
                 f"width = log2 ratio · node size = clique regions · colour = community\n"
                 + "\n".join(textwrap.wrap(f"{len(iso)} TFs with no such edge not shown: {', '.join(sorted(iso))}", 110)),
                 loc="left", fontsize=13)
    fig.savefig(a.out.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(a.out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    rows = [{"tf1": u, "tf2": v, "log2_obs_over_exp": d["w"], "shared": d["n"],
             "string_score": string_pairs.get(frozenset((u, v)), np.nan)} for u, v, d in H.edges(data=True)]
    pd.DataFrame(rows).sort_values("log2_obs_over_exp", ascending=False).to_csv(
        a.out.with_suffix(".edges.tsv"), sep="\t", index=False)
    pd.DataFrame([{"tf": n, "community": i + 1} for i, c in enumerate(comms) for n in sorted(c)]).to_csv(
        a.out.with_suffix(".communities.tsv"), sep="\t", index=False)
    print(f"wrote {a.out.with_suffix('.png')}: {H.number_of_nodes()} TFs, {H.number_of_edges()} edges "
          f"({len(both)} also in STRING), {len(comms)} communities; isolated {len(iso)}")
    for i, c in enumerate(comms):
        print(f"  community {i + 1}: {', '.join(sorted(c))}")


if __name__ == "__main__":
    main()
