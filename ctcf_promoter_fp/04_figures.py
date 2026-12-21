#!/usr/bin/env python
"""Figures: diagnostics of CTCF promoter false positives and example loci."""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyBigWig
import scipy.sparse as sp

X = "/work/users/d/y/dyy12/XuLab"
O = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp"
ap = argparse.ArgumentParser()
ap.add_argument("--counts", default=f"{O}/counts")
ap.add_argument("--res", required=True)
ap.add_argument("--examples", default="", help="comma list of chrom:start bins; default picks automatically")
a = ap.parse_args()
BIN = 1000
OMNI_BW = (f"{X}/atac_omniatac/caper_work/atac/70bfc7e8-3760-496f-bd8e-5a4bc9e02b51/"
           "call-macs2_signal_track_pooled/execution/rep.pooled.fc.signal.bigwig")
CHIP_BW = f"{X}/data/293T-con1.R1.srt.nodup.pval.signal.bigwig"
BULK = {"majority2of3": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_majority2of3.bed", "ENCFF314ZAL": f"{X}/data/CTCF_HEK293_peaks.bed",
        "GSE103651": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_HEK293T_GSE103651_peaks.bed",
        "293T-con1": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_293Tcon1_pval_peaks.bed"}
MOTIF = f"{O}/motif/CTCF_MA0139.2_fimo_p1e-4_hg38.bed"

pb = pd.read_csv(f"{a.res}/step3_bins.tsv.gz", sep="\t")
G = ["Ming_FP", "TP_promoter", "TP_distal"]
col = {"Ming_FP": "#d1495b", "TP_promoter": "#00798c", "TP_distal": "#8d96a3"}

# ---- diagnostics
pb["reads_per_cell"] = pb.ctcf_reads / pb.ctcf_cells.clip(lower=1)
pb["dup_frac"] = 1 - pb.ctcf_dedup / pb.ctcf_reads.clip(lower=1)
panels = [("log2enr_pooled", "log2 CTCF / pooled other-78-TF\n(depth-normalised)"),
          ("n_other_top1pct", "# other TFs with bin in\ntheir genome top 1%"),
          ("omni_fc", "OmniATAC fold-change"),
          ("reads_per_cell", "CTCF reads per contributing cell\n(1 = every read from a different cell)"),
          ("ctcf_reads", "CTCF pseudobulk reads")]
fig, axs = plt.subplots(1, len(panels) + 1, figsize=(3.0 * (len(panels) + 1), 3.6))
for ax, (k, lab) in zip(axs, panels):
    data = [pb.loc[pb.group == g, k].values for g in G]
    bp = ax.boxplot(data, showfliers=False, patch_artist=True, widths=0.6)
    for p, g in zip(bp["boxes"], G):
        p.set_facecolor(col[g]); p.set_alpha(0.7)
    ax.set_xticks(range(1, 4), [f"{g}\n(n={len(d)})" for g, d in zip(G, data)], fontsize=7)
    ax.set_title(lab, fontsize=9)
    if k == "ctcf_reads":
        ax.set_yscale("log")
ax = axs[-1]
fr = [pb.loc[pb.group == g, "motif"].mean() for g in G]
ax.bar(range(3), fr, color=[col[g] for g in G], alpha=0.8)
ax.set_xticks(range(3), G, fontsize=7)
ax.set_ylim(0, 1)
ax.set_title("CTCF motif (MA0139, p<1e-4)\nin the 1 kb bin", fontsize=9)
fig.tight_layout()
fig.savefig(f"{a.res}/fig_diagnostics.png", dpi=150)

# ---- per-TF signal at Ming bins vs true CTCF promoter bins
t = pd.read_csv(f"{a.res}/step3_per_tf_signal.tsv", sep="\t")
fig, ax = plt.subplots(figsize=(5, 5))
x, y = t.fold_over_genome_TP_promoter, t.fold_over_genome_Ming_FP
ax.scatter(x, y, s=14, c="#555")
for _, r in t.iterrows():
    if r.tf in ("CTCF", "STAG2", "ZNF143", "MAZ") or r.fold_over_genome_Ming_FP > np.quantile(y, 0.93):
        ax.annotate(r.tf, (r.fold_over_genome_TP_promoter, r.fold_over_genome_Ming_FP), fontsize=7,
                    color="#d1495b" if r.tf == "CTCF" else "k")
lim = [min(x.min(), y.min()) * 0.8, max(x.max(), y.max()) * 1.2]
ax.plot(lim, lim, ":", c="grey")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("TF signal at true CTCF promoter bins\n(mean CPM / genome mean)")
ax.set_ylabel("TF signal at Ming bins (bulk-negative)")
ax.set_title("Each dot = one of 79 TFs", fontsize=9)
fig.tight_layout()
fig.savefig(f"{a.res}/fig_per_tf_signal.png", dpi=150)

# ---- example loci
bi = pd.read_csv(f"{a.counts}/bin_index.tsv", sep="\t")
OFF = dict(zip(bi.chrom, bi.offset))
stats = pd.read_csv(f"{a.counts}/tf_stats.tsv", sep="\t")
tfs = list(stats.tf)
raw = sp.load_npz(f"{a.counts}/raw.npz").tocsc()
tot = np.asarray(raw.sum(1)).ravel().astype(float)
ic = tfs.index("CTCF")
oth = [i for i in range(len(tfs)) if i != ic]
bulk = {k: pd.read_csv(v, sep="\t", header=None, usecols=[0, 1, 2], names=["chrom", "start", "end"])
        for k, v in BULK.items()}
mot = pd.read_csv(MOTIF, sep="\t", header=None, names=["chrom", "start", "end", "strand", "score", "p"])

if a.examples:
    ex = [(s.split(":")[0], int(s.split(":")[1])) for s in a.examples.split(",")]
else:
    m = pb[(pb.group == "Ming_FP") & (~pb.motif)].copy()
    m = m[m.genes.notna()].sort_values(["ctcf_reads"], ascending=False)
    m = m[m.omni_fc > m.omni_fc.median()].drop_duplicates("genes")
    tp = pb[(pb.group == "TP_promoter") & (pb.motif) & pb.genes.notna()].sort_values("ctcf_reads", ascending=False)
    ex = [(r.chrom, r.start) for r in m.head(2).itertuples()] + [(r.chrom, r.start) for r in tp.head(1).itertuples()]
pd.DataFrame(ex, columns=["chrom", "bin_start"]).to_csv(f"{a.res}/example_loci.tsv", sep="\t", index=False)

bw_o, bw_c = pyBigWig.open(OMNI_BW), pyBigWig.open(CHIP_BW)
W = 10
for chrom, s in ex:
    lo, hi = s - W * BIN, s + (W + 1) * BIN
    g0 = OFF[chrom] + lo // BIN
    idx = np.arange(g0, g0 + 2 * W + 1)
    sub = raw[:, idx].toarray().astype(float)
    cp = sub / tot[:, None] * 1e6
    lab = pb[(pb.chrom == chrom) & (pb.start == s)]
    genes = lab.genes.iloc[0] if len(lab) else ""
    grp = lab.group.iloc[0] if len(lab) else ""
    xs = np.arange(lo, hi, BIN) + BIN / 2
    fig, axs = plt.subplots(6, 1, figsize=(8, 8.5), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.2, 1.2, 2.6, 1.2, 1.2, 0.8]))
    axs[0].bar(xs, cp[ic], width=BIN * 0.9, color="#d1495b")
    axs[0].set_ylabel("CTCF\nCPM", fontsize=8)
    axs[0].set_title(f"{chrom}:{s:,}-{s + BIN:,}  {genes}  [{grp}]  CTCF reads={int(sub[ic, W])}", fontsize=9)
    pooled = sub[oth].sum(0) / tot[oth].sum() * 1e6
    axs[1].bar(xs, pooled, width=BIN * 0.9, color="#555")
    axs[1].set_ylabel("other 78 TFs\npooled CPM", fontsize=8)
    z = np.log2(cp[oth] + 1)
    z = z / np.maximum(z.max(1, keepdims=True), 1e-9)
    order = np.argsort(-cp[oth][:, W])
    axs[2].imshow(z[order], aspect="auto", cmap="Greys", extent=[lo, hi, len(oth), 0], interpolation="nearest")
    axs[2].set_ylabel("78 TFs (row-scaled\nlog CPM, sorted)", fontsize=8)
    axs[2].set_yticks([])
    v = np.nan_to_num(np.array(bw_o.values(chrom, lo, hi), dtype=float))
    axs[3].fill_between(np.arange(lo, hi), v, color="#edae49", lw=0)
    axs[3].set_ylabel("OmniATAC\nfold-change", fontsize=8)
    v = np.nan_to_num(np.array(bw_c.values(chrom, lo, hi), dtype=float))
    axs[4].fill_between(np.arange(lo, hi), v, color="#00798c", lw=0)
    axs[4].set_ylabel("bulk CTCF ChIP\n-log10 p (293T-con1)", fontsize=8)
    for j, (k, d) in enumerate(bulk.items()):
        dd = d[(d.chrom == chrom) & (d.end > lo) & (d.start < hi)]
        for r in dd.itertuples():
            axs[5].plot([r.start, r.end], [j, j], lw=5, c="#00798c", solid_capstyle="butt")
        axs[5].text(lo, j, k + " ", ha="right", va="center", fontsize=6)
    mm = mot[(mot.chrom == chrom) & (mot.end > lo) & (mot.start < hi)]
    axs[5].plot(mm.start, [len(bulk)] * len(mm), "v", c="k", ms=4)
    axs[5].text(lo, len(bulk), "CTCF motif ", ha="right", va="center", fontsize=6)
    axs[5].set_ylim(-0.7, len(bulk) + 0.7)
    axs[5].set_yticks([])
    for ax in axs:
        ax.axvspan(s, s + BIN, color="#d1495b", alpha=0.08, lw=0)
        ax.tick_params(labelsize=7)
    axs[5].set_xlim(lo, hi)
    fig.tight_layout()
    tag = (genes.split(",")[0] or f"{chrom}_{s}").replace("/", "_")
    fig.savefig(f"{a.res}/fig_example_{grp}_{tag}.png", dpi=150)
    plt.close(fig)
print(ex)
