#!/usr/bin/env python3
"""fig8: GOChord-style chord diagram linking TFs (left arc) to the top multi-TF clique hubs
(right arc). Ribbon width = number of that TF's cliques in the hub; ribbon colour = hub.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import PathPatch, Wedge
from matplotlib.path import Path as MPath
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
HUBCOL = ["#4C8BC9", "#F2B705", "#7B3F9E", "#E0475A", "#59C1C4", "#E8743B", "#5E7183", "#2E9E5B",
          "#B5838D", "#8C6D31"]


def pol(theta, r=1.0):
    return r * math.cos(theta), r * math.sin(theta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hub-dir", type=Path, required=True)
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ch = pd.read_csv(a.hub_dir / "multi_tf_clique_hubs.tsv", sep="\t").head(a.top).reset_index(drop=True)
    links = []
    for i, r in ch.iterrows():
        for x in r.tfs.split(","):
            t, n = x[:-1].split("(")
            links.append((t, i, int(n)))
    L = pd.DataFrame(links, columns=["tf", "hub", "n"])
    # TFs ordered by the first hub they join, then by total cliques
    first = L.groupby("tf").hub.min()
    tot = L.groupby("tf").n.sum()
    tfs = sorted(first.index, key=lambda t: (first[t], -tot[t]))
    hub_w = L.groupby("hub").n.sum()

    gap = math.radians(0.6)
    # right half (hubs): from +80 deg down to -80 deg; left half (TFs): from 100 deg to 260 deg
    R0, R1 = math.radians(80), math.radians(-80)
    span = (R0 - R1) - gap * (len(ch) - 1)
    hub_pos, cur = {}, R0
    for i in range(len(ch)):
        w = span * hub_w[i] / hub_w.sum()
        hub_pos[i] = [cur, cur - w, cur]  # start, end, running cursor for ribbons
        cur -= w + gap
    T0, T1 = math.radians(100), math.radians(260)
    tspan = (T1 - T0) - gap * 0.5 * (len(tfs) - 1)
    tf_pos, cur = {}, T0
    for t in tfs:
        w = tspan / len(tfs)
        tf_pos[t] = [cur, cur + w, cur]
        cur += w + gap * 0.5

    fig, ax = plt.subplots(figsize=(15, 13))
    ax.set_aspect("equal")
    ax.axis("off")
    rin = 0.93
    ylast = 9
    for i in range(len(ch)):
        s, e, _ = hub_pos[i]
        ax.add_patch(Wedge((0, 0), 1.0, math.degrees(e), math.degrees(s), width=0.07, color=HUBCOL[i % 10]))
        mid = (s + e) / 2
        x, y = pol(mid, 1.06)
        y = min(y, ylast - 0.14)
        ylast = y
        r = ch.loc[i]
        ax.text(x, y, f"{r.locus}\n{r.n_tfs} TFs · {r.n_cliques} cliques", ha="left", va="center", fontsize=12,
                color="#222")
    for t in tfs:
        s, e, _ = tf_pos[t]
        hub0 = first[t]
        nh = (L.tf == t).sum()
        ax.add_patch(Wedge((0, 0), 1.0, math.degrees(s), math.degrees(e), width=0.05,
                           color=plt.get_cmap("Greys")(0.25 + 0.75 * nh / len(ch))))
        mid = (s + e) / 2
        x, y = pol(mid, 1.03)
        rot = math.degrees(mid) - 180
        ax.text(x, y, t, ha="right", va="center", rotation=rot, rotation_mode="anchor", fontsize=11)
    for (t, i, n) in sorted(links, key=lambda z: z[1], reverse=True):
        ts, te, tc = tf_pos[t]
        w_t = (te - ts) * n / tot[t]
        a1, a2 = tc, tc + w_t
        tf_pos[t][2] = a2
        hs, he, hc = hub_pos[i]
        w_h = (hs - he) * n / hub_w[i]
        b1, b2 = hc, hc - w_h
        hub_pos[i][2] = b2
        p = [pol(a1, rin), pol(a2, rin), (0, 0), pol(b1, rin), pol(b2, rin), (0, 0), pol(a1, rin)]
        verts = [p[0], pol((a1 + a2) / 2, rin * 1.0), p[1], p[2], p[4], pol((b1 + b2) / 2, rin), p[3], p[5], p[0]]
        codes = [MPath.MOVETO, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3,
                 MPath.CURVE3, MPath.CURVE3, MPath.CURVE3, MPath.CURVE3]
        ax.add_patch(PathPatch(MPath(verts, codes), fc=HUBCOL[i % 10], ec="none", alpha=0.62))
    ax.set_xlim(-1.45, 1.75)
    ax.set_ylim(-1.2, 1.2)
    ax.set_title(f"TFs (left) and the top {len(ch)} hub cores (right; one per gene)\n"
                 "ribbon width = share of that TF's cliques in each hub · TF box shade = number of these hubs the TF is in · ENCODE blacklist removed",
                 loc="left", fontsize=14)
    fig.savefig(a.out.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(a.out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    print("wrote", a.out.with_suffix(".png"), len(tfs), "TFs")


if __name__ == "__main__":
    main()
