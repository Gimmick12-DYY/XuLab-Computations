#!/usr/bin/env python3
"""fig5: locus view of one multi-TF clique hub.

Top to bottom: wild-type HEK293T Hi-C (10 kb, balanced, log) as a triangle; Peakachu loops
(score >= cutoff, 5 kb and 10 kb) as arcs; one row per TF with that TF's clique edges in the
hub as arcs; merged hub regions coloured by how many TFs' cliques include them.
"""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import cooler
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})


def parse(r):
    c, se = r.split(":")
    s, e = se.split("-")
    return c, int(s), int(e)


def arc(x1, x2, h, up=True, n=40):
    t = np.linspace(0, np.pi, n)
    xs = (x1 + x2) / 2 + (x2 - x1) / 2 * np.cos(t[::-1])
    ys = h * np.sin(t) * (1 if up else -1)
    return np.column_stack((xs, ys))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hub-dir", type=Path, required=True)
    ap.add_argument("--rank", type=int, default=0, help="which hub (0 = most TFs) after skipping repeats")
    ap.add_argument("--inputs", type=Path, required=True, help="inputs.tsv of the hub run (tf, cliques.tsv, regions)")
    ap.add_argument("--mcool", type=Path, required=True)
    ap.add_argument("--loops-dir", type=Path, required=True)
    ap.add_argument("--cutoff", default="0.7")
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--max-repeat", type=float, default=0.5)
    ap.add_argument("--pad", type=int, default=150_000)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ch = pd.read_csv(a.hub_dir / "multi_tf_clique_hubs.tsv", sep="\t")
    hr = pd.read_csv(a.hub_dir / "hub_regions.tsv", sep="\t")
    ntf = dict(zip(hr.hub_region, hr.n_tfs))
    # skip hubs whose regions are mostly repeat-masked sequence
    fai = {l.split()[0]: tuple(map(int, l.split()[1:5])) for l in open(str(a.fasta) + ".fai")}
    fh = open(a.fasta, "rb")

    def repfrac(reg):
        c, s, e = parse(reg)
        n, off, lb, lby = fai[c]
        p0, p1 = off + (s // lb) * lby + s % lb, off + (e // lb) * lby + e % lb
        fh.seek(p0)
        seq = fh.read(p1 - p0).replace(b"\n", b"").decode()
        return sum(x.islower() for x in seq) / max(len(seq), 1)

    good = []
    for r in ch.itertuples():
        regs = r.hub_regions.split(";")
        if np.mean([repfrac(x) for x in regs]) <= a.max_repeat:
            good.append(r)
    hub = good[a.rank]
    regs = [parse(x) for x in hub.hub_regions.split(";")]
    chrom = regs[0][0]
    lo = max(0, min(s for _, s, _ in regs) - a.pad)
    hi = max(e for _, _, e in regs) + a.pad
    print(f"hub {hub.locus}: {hub.n_tfs} TFs, {hub.n_cliques} cliques, window {chrom}:{lo}-{hi}")

    # clique regions per TF for the cliques in this hub
    paths = {l.split("\t")[0]: l.split("\t")[1] for l in a.inputs.read_text().splitlines()}
    want = {}
    for node in hub.cliques.split(";"):
        tf, cid = node.split("|")
        # loop-supported runs name single edges "<clique>:<i>-<j>" (region indices within the clique)
        base, _, ij = cid.partition(":")
        pair = tuple(map(int, ij.split("-"))) if ij else None
        want.setdefault(tf, {}).setdefault(base, set()).add(pair)
    tf_edges = {}
    for tf, cids in want.items():
        d = pd.read_csv(paths[tf], sep="\t", usecols=["clique_id", "regions"])
        d = d[d.clique_id.astype(str).isin(cids)]
        es = set()
        for cid_, rr in zip(d.clique_id.astype(str), d.regions):
            pk = [parse(x) for x in rr.split(";")]
            pairs = cids[cid_]
            if None in pairs:
                pairs = set(combinations(range(len(pk)), 2))
            for i, j in pairs:
                p, q = pk[i], pk[j]
                es.add(tuple(sorted(((p[1] + p[2]) // 2, (q[1] + q[2]) // 2))))
        tf_edges[tf] = sorted(es)
    order = sorted(tf_edges, key=lambda t: -len(tf_edges[t]))

    clr = cooler.Cooler(f"{a.mcool}::/resolutions/10000")
    M = clr.matrix(balance=True).fetch(f"{chrom}:{lo}-{hi}")
    M = np.log10(np.nan_to_num(M) + 1e-4)
    binsz = 10_000
    n = M.shape[0]
    x0 = (lo // binsz) * binsz

    loops = []
    for res in ("5000", "10000"):
        f = a.loops_dir / f"peakachu_{res}.loops.{a.cutoff}.bedpe"
        for ln in open(f):
            p = ln.split()
            if p[0] != chrom:
                continue
            m1, m2 = (int(p[1]) + int(p[2])) // 2, (int(p[4]) + int(p[5])) // 2
            if lo <= m1 <= hi and lo <= m2 <= hi:
                loops.append((m1, m2, res))

    nrow = len(order)
    fig = plt.figure(figsize=(14, 6 + 0.42 * nrow))
    hh = 4.2 / (6 + 0.42 * nrow)
    axh = fig.add_axes([0.12, 1 - hh - 0.06, 0.82, hh])
    # Hi-C triangle: rotate the upper triangle 45 degrees
    X, Y = np.meshgrid(np.arange(n + 1), np.arange(n + 1))
    xs = x0 + (X + Y) / 2 * binsz
    ys = (Y - X) / 2 * binsz
    Mu = np.triu(M)
    Mu[np.tril_indices(n, -1)] = np.nan
    axh.pcolormesh(xs, ys, np.ma.masked_invalid(Mu.T), cmap="Reds",
                   vmin=np.nanpercentile(M, 40), vmax=np.nanpercentile(M, 99.5), shading="flat", rasterized=True)
    axh.set_ylim(0, (hi - lo) / 2)
    axh.set_xlim(lo, hi)
    axh.axis("off")
    axh.set_title(f"{hub.locus} · {hub.n_tfs} TFs, {hub.n_cliques} cliques · wild-type HEK293T Hi-C (10 kb)",
                  loc="left", fontsize=13)
    ax = fig.add_axes([0.12, 0.06, 0.82, 1 - hh - 0.14], sharex=axh)
    y = 0
    span = hi - lo
    # loops (downward arcs at the top of the lower panel)
    for m1, m2, res in loops:
        c = arc(m1, m2, 0.9, up=False)
        c[:, 1] += y
        ax.plot(c[:, 0], c[:, 1], color="#0072B2" if res == "10000" else "#D81B60", lw=1.0, alpha=0.6)
    ax.text(lo - 0.01 * span, y - 0.45, f"loops ≥{a.cutoff}", ha="right", va="center", fontsize=11)
    y -= 1.6
    # hub regions
    for c, s, e in regs:
        k = ntf.get(f"{c}:{s}-{e}", 1)
        ax.add_patch(plt.Rectangle((s, y - 0.3), max(e - s, span / 400), 0.6,
                                   color=plt.get_cmap("viridis")(min(k, 30) / 30)))
    ax.text(lo - 0.01 * span, y, "hub regions\n(colour = #TFs)", ha="right", va="center", fontsize=10)
    y -= 1.2
    tfcol = plt.get_cmap("tab20")
    for i, tf in enumerate(order):
        segs = []
        for m1, m2 in tf_edges[tf]:
            c = arc(m1, m2, 0.38)
            c[:, 1] += y - 0.2
            segs.append(c)
        ax.add_collection(LineCollection(segs, colors=[tfcol(i % 20)], linewidths=1.6))
        ax.text(lo - 0.01 * span, y, tf, ha="right", va="center", fontsize=10, color=tfcol(i % 20), fontweight="bold")
        y -= 0.42 * 1.0 + 0.15
    ax.set_ylim(y, 0.4)
    ax.set_yticks([])
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.set_xlabel(f"{chrom} position (Mb)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:.2f}"))
    ax.text(hi, 0.3, "loops: pink 5 kb · blue 10 kb; rows: each TF's clique edges in this hub",
            ha="right", fontsize=10, color="#555")
    fig.savefig(a.out.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(a.out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    print("wrote", a.out.with_suffix(".png"))


if __name__ == "__main__":
    main()
