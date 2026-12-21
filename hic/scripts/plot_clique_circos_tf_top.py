#!/usr/bin/env python3
"""Circos map of RBBP4 clique edges with the TF co-binding edges on top.

Every clique edge is drawn as a prominent chord; loop-supported edges get a wide,
light Peakachu-loop band underneath (5 kb pink, 10 kb blue), so the TF edges stay
in front and the loops read as support behind them.
"""
from __future__ import annotations

import argparse
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.path import Path as MplPath
from matplotlib.patches import PathPatch
import numpy as np
import pandas as pd

import plot_cicero_loop_cliques as M

TF_SUP = "#7A0F3A"    # loop-supported TF edge
TF_OTHER = "#3B4A5C"  # other TF edge
LOOP5_BAND = "#F48FB1"
LOOP10_BAND = "#90CAF9"
GOLD = "#F2B705"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cliques", type=Path, required=True)
    ap.add_argument("--loop-edges", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--subtitle", default="")
    args = ap.parse_args()
    cliques = pd.read_csv(args.cliques, sep="\t")
    hits = pd.read_csv(args.loop_edges, sep="\t")
    CHROMS, HG38 = M.CHROMS, M.HG38

    gap = math.radians(1.6)
    usable = 2 * math.pi - gap * len(CHROMS)
    genome = sum(HG38.values())
    spans, cursor = {}, math.pi / 2
    for chrom in CHROMS:
        width = usable * HG38[chrom] / genome
        spans[chrom] = (cursor, cursor - width)
        cursor -= width + gap

    def theta(chrom, pos):
        start, end = spans[chrom]
        return start + (end - start) * pos / HG38[chrom]

    def xy(t, r):
        return r * math.cos(t), r * math.sin(t)

    hit_res = {M.edge_key(str(r.peak1), str(r.peak2)): str(r.resolution)
               for r in hits.itertuples(index=False)}
    edges, regions = [], set()
    for row in cliques.itertuples(index=False):
        peaks = str(row.regions).split(";")
        regions.update(peaks)
        edges.extend(M.edge_key(a, b) for a, b in combinations(peaks, 2))
    edges = list(dict.fromkeys(edges))

    fig, ax = plt.subplots(figsize=(17, 17), facecolor=M.BG)
    ax.set_facecolor(M.BG)
    ring = ("#495867", "#8493A3")
    for i, chrom in enumerate(CHROMS):
        s, e = spans[chrom]
        ts = np.linspace(s, e, 120)
        ax.plot(np.cos(ts), np.sin(ts), color=ring[i % 2], lw=8, solid_capstyle="butt", zorder=5)
        lx, ly = xy((s + e) / 2, 1.075)
        ax.text(lx, ly, chrom.replace("chr", ""), ha="center", va="center",
                fontsize=9, fontweight="bold", color=M.INK)

    def chord(a, b, color, lw, alpha, zorder, dashed=False, r=0.93):
        p1, p2 = M.parse_peak(a), M.parse_peak(b)
        if p1[0] not in spans or p2[0] not in spans:
            return
        t1, t2 = theta(p1[0], (p1[1] + p1[2]) / 2), theta(p2[0], (p2[1] + p2[2]) / 2)
        x1, y1 = xy(t1, r)
        x2, y2 = xy(t2, r)
        mid = math.atan2(math.sin(t1) + math.sin(t2), math.cos(t1) + math.cos(t2))
        cx, cy = xy(mid, 0.45)
        path = MplPath([(x1, y1), (cx, cy), (x2, y2)], [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3])
        ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, lw=lw, alpha=alpha,
                               linestyle="--" if dashed else "-", capstyle="round", zorder=zorder))

    # loops underneath: wide light bands for loop-supported edges
    for a, b in edges:
        res = hit_res.get((a, b))
        if res is not None:
            chord(a, b, LOOP5_BAND if res == "5000" else LOOP10_BAND, 6.5, 0.55, 1)
    # TF clique edges on top
    for a, b in edges:
        if (a, b) not in hit_res:
            chord(a, b, TF_OTHER, 0.9, 0.55, 3)
    # cliques whose every edge is on a loop: gold
    full = set()
    n_full = 0
    for row in cliques.itertuples(index=False):
        es = [M.edge_key(a, b) for a, b in combinations(str(row.regions).split(";"), 2)]
        if es and all(e in hit_res for e in es):
            full.update(es)
            n_full += 1
    for a, b in edges:
        if (a, b) in hit_res and (a, b) not in full:
            chord(a, b, TF_SUP, 1.6, 0.95, 4)
    for a, b in edges:
        if (a, b) in full:
            chord(a, b, "#111111", 3.4, 0.9, 5)
            chord(a, b, GOLD, 2.2, 1.0, 6)
    # TF peaks as inner ticks
    for peak in regions:
        c, s, e = M.parse_peak(peak)
        if c not in spans:
            continue
        t = theta(c, (s + e) / 2)
        x1, y1 = xy(t, 0.93)
        x2, y2 = xy(t, 0.975)
        ax.plot([x1, x2], [y1, y2], color=TF_SUP, lw=0.8, alpha=0.9, zorder=6)

    n_sup = sum(1 for k in edges if k in hit_res)
    ax.text(0, 0.08, "RBBP4", ha="center", va="center", fontsize=26, fontweight="bold", color=M.INK)
    ax.text(0, -0.04, f"{len(cliques):,} cliques · {len(edges):,} co-binding edges",
            ha="center", fontsize=13, color="#5C626B")
    ax.text(0, -0.12, f"{n_sup:,} edges on a Hi-C loop", ha="center", fontsize=13, color="#5C626B")
    ax.text(0, -0.20, f"{n_full:,} cliques with every edge on a loop", ha="center", fontsize=13, color="#B38600")
    ax.set_title("Genome-wide RBBP4 co-binding cliques with Hi-C loop support\n" + args.subtitle,
                 loc="left", fontsize=17, fontweight="bold", color=M.INK, pad=16)
    handles = [
        Line2D([0], [0], color=TF_OTHER, lw=1.2, alpha=0.7, label="RBBP4 clique edge"),
        Line2D([0], [0], color=TF_SUP, lw=2.2, label="RBBP4 clique edge on a loop"),
        Line2D([0], [0], color=GOLD, lw=3, label=f"clique with every edge on a loop ({n_full})"),
        Line2D([0], [0], color=LOOP5_BAND, lw=7, alpha=0.7, label="Peakachu 5 kb loop (underneath)"),
        Line2D([0], [0], color=LOOP10_BAND, lw=7, alpha=0.7, label="Peakachu 10 kb loop (underneath)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False, fontsize=11)
    ax.set_xlim(-1.18, 1.18)
    ax.set_ylim(-1.18, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")
    M.save_both(fig, args.out)
    print(f"wrote {args.out}: {len(edges)} edges, {n_sup} loop-supported")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
