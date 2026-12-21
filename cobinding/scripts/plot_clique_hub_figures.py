#!/usr/bin/env python3
"""Figures for the cross-TF clique hub analysis (outputs of clique_hub_overlap.py).

fig1  regions by number of TFs whose cliques include them, observed vs accessibility-matched
      null (median + 95% band), all regions and blacklist removed
fig2  TF x TF shared clique regions, log2 (obs+1)/(exp+1), clustered, known complexes boxed
fig3  multi-TF clique hubs (>=3 TFs) x TF, cliques per TF, with loop-anchor fraction
fig4  fraction of hub regions on a Hi-C loop anchor by number of TFs, observed vs null
fig6  sequence features by number of TFs (+ one null draw): distance to TSS, CpG o/e, GC,
      repeat (soft-masked) fraction
"""
from __future__ import annotations

import argparse
import gzip
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

plt.rcParams.update({"font.size": 13, "axes.titlesize": 15, "axes.labelsize": 14,
                     "svg.fonttype": "none", "pdf.fonttype": 42})
INK, OBS, NULLC, HI = "#20242A", "#B5123E", "#7C8693", "#F2B705"
COMPLEXES = [("EZH2", "MTF2", "PRC2"), ("RBBP4", "MBD3", "NuRD"), ("RBBP7", "MBD3", "NuRD"),
             ("RBBP4", "RBBP7", "NuRD"), ("MAZ", "ZNF143", "MAZ/ZNF143"), ("WIZ", "ZNF644", "WIZ/ZNF644")]
BINS = ["1", "2", "3-4", "5-9", ">=10"]


def save(fig, out: Path):
    fig.savefig(out.with_suffix(".png"), dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", out.with_suffix(".png"))


def fig1(dirs, out):
    fig, axes = plt.subplots(1, len(dirs), figsize=(7.2 * len(dirs), 5.6), sharey=True)
    for ax, (lab, d) in zip(np.atleast_1d(axes), dirs):
        ob = pd.read_csv(d / "obs_ntf_hist.tsv", sep="\t")
        nh = pd.read_csv(d / "null_ntf_hist.tsv", sep="\t")
        k = ob.n_tfs.values
        med = nh.median().values[: len(k)]
        lo, hi = nh.quantile(0.025).values[: len(k)], nh.quantile(0.975).values[: len(k)]
        ax.bar(k, ob.observed, color=OBS, width=0.8, label="observed", zorder=3)
        ax.fill_between(k, np.maximum(lo, 0.5), np.maximum(hi, 0.5), color=NULLC, alpha=0.35,
                        step="mid", label="null 95% range", zorder=2)
        ax.step(k, np.maximum(med, 0.5), where="mid", color=NULLC, lw=2, label="null median", zorder=4)
        ax.set_yscale("log")
        ax.set_xlabel("Number of TFs whose cliques include the region")
        ax.set_title(lab, loc="left")
        o10 = ob.loc[ob.n_tfs >= 10, "observed"].sum()
        n10 = nh[[c for c in nh.columns if int(c) >= 10]].sum(axis=1)
        o20 = ob.loc[ob.n_tfs >= 20, "observed"].sum()
        ax.text(0.97, 0.95, f"≥10 TFs: {o10:,} observed vs {np.median(n10):.0f} expected\n≥20 TFs: {o20:,} observed",
                transform=ax.transAxes, ha="right", va="top", fontsize=12, color=INK)
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Hub regions")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(0.97, 0.82))
    fig.suptitle("Regions shared by many TFs' co-accessibility cliques", x=0.01, ha="left",
                 fontsize=16, fontweight="bold")
    save(fig, out)


def fig2(d, out):
    pt = pd.read_csv(d / "tf_pair_shared_regions.tsv", sep="\t")
    tfs = sorted(set(pt.tf1) | set(pt.tf2))
    ix = {t: i for i, t in enumerate(tfs)}
    M = np.zeros((len(tfs), len(tfs)))
    N = np.zeros_like(M)
    for r in pt.itertuples():
        v = np.log2(r.obs_over_expected)
        M[ix[r.tf1], ix[r.tf2]] = M[ix[r.tf2], ix[r.tf1]] = v
        N[ix[r.tf1], ix[r.tf2]] = N[ix[r.tf2], ix[r.tf1]] = r.shared_clique_regions
    D = np.max(M) - M
    np.fill_diagonal(D, 0)
    order = leaves_list(linkage(squareform(D, checks=False), "average"))
    Mo = M[np.ix_(order, order)]
    No = N[np.ix_(order, order)]
    show = np.where(No >= 3, Mo, np.nan)
    np.fill_diagonal(show, np.nan)
    names = [tfs[i] for i in order]
    fig, ax = plt.subplots(figsize=(15, 13.5))
    vmax = np.nanpercentile(np.abs(show), 99)
    im = ax.imshow(show, cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_facecolor("#EEEEEE")
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=9)
    ax.set_yticks(range(len(names)), names, fontsize=9)
    pos = {t: i for i, t in enumerate(names)}
    for a, b, lab in COMPLEXES:
        if a in pos and b in pos:
            for i, j in ((pos[a], pos[b]), (pos[b], pos[a])):
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, lw=2.2,
                                       ec="#111111" if lab != "NuRD" else "#2E7D32"))
    cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("log2 (observed + 1) / (expected + 1)\nshared clique regions vs accessibility-matched null")
    ax.set_title("TF × TF sharing of clique regions (grey: <3 shared regions)\n"
                 "black boxes: PRC2, MAZ/ZNF143, WIZ/ZNF644 · green boxes: NuRD pairs",
                 loc="left", fontsize=14)
    save(fig, out)


def fig3(d, out):
    ch = pd.read_csv(d / "multi_tf_clique_hubs.tsv", sep="\t")
    ch = ch[ch.n_tfs >= 3].reset_index(drop=True)
    recs = []
    for i, r in ch.iterrows():
        for x in r.tfs.split(","):
            t, n = x[:-1].split("(")
            recs.append((i, t, int(n)))
    m = pd.DataFrame(recs, columns=["hub", "tf", "n"]).pivot(index="hub", columns="tf", values="n").fillna(0)
    col_order = m.astype(bool).sum().sort_values(ascending=False).index
    m = m[col_order]
    fig = plt.figure(figsize=(17, 14))
    ax = fig.add_axes([0.08, 0.1, 0.78, 0.8])
    axl = fig.add_axes([0.87, 0.1, 0.06, 0.8])
    im = ax.imshow(np.log2(m.values + 1), aspect="auto", cmap="magma_r", interpolation="nearest")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=90, fontsize=9)
    labs = [f"{ch.locus[i]}  ({ch.n_tfs[i]} TFs)" for i in m.index]
    ax.set_yticks(range(m.shape[0]), labs if m.shape[0] <= 60 else [""] * m.shape[0], fontsize=7)
    ax.set_ylabel(f"{m.shape[0]} multi-TF clique hubs (≥3 TFs), sorted by number of TFs")
    axl.barh(range(m.shape[0]), ch.loc[m.index, "frac_regions_on_loop_anchor"], color="#0072B2")
    axl.set_xlim(0, 1)
    axl.set_ylim(m.shape[0] - 0.5, -0.5)
    axl.set_xlabel("frac. regions\non loop anchor", fontsize=11)
    plt.setp(axl.get_yticklabels(), visible=False)
    cax = fig.add_axes([0.3, 0.0, 0.35, 0.012])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_label("log2 (cliques of that TF in the hub + 1)")
    fig.suptitle("Which TFs make up each multi-TF clique hub", x=0.08, ha="left", fontsize=16, fontweight="bold")
    save(fig, out)


def fig4(dirs, out):
    fig, axes = plt.subplots(1, len(dirs), figsize=(7 * len(dirs), 5.4), sharey=True)
    for ax, (lab, d) in zip(np.atleast_1d(axes), dirs):
        ob = pd.read_csv(d / "obs_loop_by_bin.tsv", sep="\t").set_index("bin")
        nl = pd.read_csv(d / "null_loop_by_bin.tsv", sep="\t")
        data = [nl[b].dropna().values for b in BINS]
        keep = [i for i, x in enumerate(data) if len(x)]
        vp = ax.violinplot([data[i] for i in keep], positions=keep, showextrema=False, widths=0.7)
        for b in vp["bodies"]:
            b.set_facecolor(NULLC); b.set_alpha(0.45)
        ax.scatter(range(len(BINS)), ob.loc[BINS, "frac"], color=OBS, s=70, zorder=3, label="observed")
        for i, b in enumerate(BINS):
            ax.text(i, ob.loc[b, "frac"] + 0.02, f"n={int(ob.loc[b, 'n_regions']):,}", ha="center", fontsize=10)
        ax.set_xticks(range(len(BINS)), BINS)
        ax.set_xlabel("Number of TFs whose cliques include the region")
        ax.set_title(lab, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("Fraction of regions on a Hi-C loop anchor")
    np.atleast_1d(axes)[0].legend(frameon=False, loc="upper left")
    fig.suptitle("Loop-anchor overlap by TF count (wild-type Hi-C, Peakachu ≥0.7, 5 kb ∪ 10 kb); grey = null",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    save(fig, out)


class Fasta:
    def __init__(self, fa: Path):
        self.fh = open(fa, "rb")
        self.idx = {}
        for ln in open(str(fa) + ".fai"):
            c, n, off, lb, lby = ln.split()[:5]
            self.idx[c] = (int(n), int(off), int(lb), int(lby))

    def get(self, c, s, e):
        n, off, lb, lby = self.idx[c]
        s, e = max(0, s), min(n, e)
        a = off + (s // lb) * lby + s % lb
        b = off + (e // lb) * lby + e % lb
        self.fh.seek(a)
        return self.fh.read(b - a).replace(b"\n", b"").decode()


def features(regions, fa: Fasta, tss):
    rows = []
    for reg in regions:
        c, se = reg.split(":")
        s, e = map(int, se.split("-"))
        seq = fa.get(c, s, e)
        if not seq:
            continue
        up = seq.upper()
        L = len(up)
        g, cc, cg = up.count("G"), up.count("C"), up.count("CG")
        rep = sum(ch.islower() for ch in seq) / L
        oe = cg * L / (cc * g) if cc and g else 0.0
        t = tss.get(c)
        mid = (s + e) // 2
        dist = np.min(np.abs(t - mid)) if t is not None else np.nan
        rows.append((np.log10(dist + 1), oe, (g + cc) / L, rep))
    return pd.DataFrame(rows, columns=["log10 distance to TSS (bp)", "CpG observed/expected",
                                       "GC fraction", "repeat (soft-masked) fraction"])


def fig6(d, out, fa_path, tss_path):
    fa = Fasta(fa_path)
    tss = {}
    with gzip.open(tss_path, "rt") as fh:
        for ln in fh:
            f = ln.split()
            tss.setdefault(f[0], []).append(int(f[1]))
    tss = {c: np.sort(np.array(v)) for c, v in tss.items()}
    hr = pd.read_csv(d / "hub_regions.tsv", sep="\t")
    hr["bin"] = pd.cut(hr.n_tfs, [0, 1, 2, 4, 9, 10 ** 6], labels=BINS)
    nd = pd.read_csv(d / "null_draw0_regions.tsv", sep="\t")
    groups = []
    rng = np.random.default_rng(0)
    for b in BINS:
        r = hr.loc[hr.bin == b, "hub_region"].values
        if len(r) > 3000:
            r = rng.choice(r, 3000, replace=False)
        groups.append((b, features(r, fa, tss)))
    nr = nd.region.values
    groups.append(("null\n(all)", features(rng.choice(nr, min(3000, len(nr)), replace=False), fa, tss)))
    cols = groups[0][1].columns
    fig, axes = plt.subplots(1, 4, figsize=(22, 5.4))
    for ax, col in zip(axes, cols):
        data = [g[col].dropna().values for _, g in groups]
        bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
        for i, p in enumerate(bp["boxes"]):
            p.set_facecolor(NULLC if i == len(groups) - 1 else OBS); p.set_alpha(0.55)
        ax.set_xticks(range(1, len(groups) + 1), [g[0] for g in groups])
        ax.set_title(col, fontsize=13)
        ax.set_xlabel("TFs whose cliques include the region")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Sequence features of hub regions by TF count (grey: accessibility-matched null draw)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    save(fig, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--all", type=Path, required=True)
    ap.add_argument("--filtered", type=Path, required=True)
    ap.add_argument("--fasta", type=Path, required=True)
    ap.add_argument("--tss", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--single", default=None,
                    help="label for a single-panel run on --filtered only (e.g. loop-supported edges); skips fig4")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    o = lambda n: a.out_dir / f"{a.prefix}{n}"
    if a.single:
        dirs = [(a.single, a.filtered)]
        fig1(dirs, o("fig1_hub_regions_vs_null"))
        fig2(a.filtered, o("fig2_tf_pair_sharing_heatmap"))
        fig6(a.filtered, o("fig6_features_by_tf_count"), a.fasta, a.tss)
        return
    dirs = [("All regions", a.all), ("ENCODE blacklist removed", a.filtered)]
    fig1(dirs, o("fig1_hub_regions_vs_null"))
    fig2(a.filtered, o("fig2_tf_pair_sharing_heatmap"))
    fig3(a.filtered, o("fig3_multi_tf_clique_hubs"))
    fig4(dirs, o("fig4_loop_anchor_by_tf_count"))
    fig6(a.all, o("fig6_features_by_tf_count"), a.fasta, a.tss)


if __name__ == "__main__":
    main()
