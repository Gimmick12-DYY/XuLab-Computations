#!/usr/bin/env python
"""CTCF promoter false positives in single-cell CTCF data: counts, diagnostics,
filters scored against bulk CTCF ChIP-seq.

Inputs: 01_build_counts.py output (1 kb bins, hg38), FIMO CTCF hits, bulk CTCF
peak sets, ATAC union, OmniATAC fold-change bigWig, ENCODE GENCODE TSS file.
"""
import argparse
import gzip
import json
import os

import numpy as np
import pandas as pd
import pyBigWig
import scipy.sparse as sp
from scipy.stats import poisson
from sklearn.metrics import average_precision_score, roc_auc_score

X = "/work/users/d/y/dyy12/XuLab"
O = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp"
ap = argparse.ArgumentParser()
ap.add_argument("--counts", default=f"{O}/counts")
ap.add_argument("--motif", default=f"{O}/motif/CTCF_MA0139.2_fimo_p1e-4_hg38.bed")
ap.add_argument("--out", default="")
ap.add_argument("--min-reads", type=int, default=10)
a = ap.parse_args()
a.out = a.out or f"{O}/results_minreads{a.min_reads}"
os.makedirs(a.out, exist_ok=True)
BIN = 1000

BULK = {
    "majority2of3": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_majority2of3.bed",
    "ENCFF314ZAL": f"{X}/data/CTCF_HEK293_peaks.bed",
    "GSE103651": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_HEK293T_GSE103651_peaks.bed",
    "293T-con1": f"/vast/som/xujie_lab/data_share/293T_TF/CTCF_293Tcon1_pval_peaks.bed",
}
ATAC_UNION = f"{X}/data/HEK293T_ATAC_union3.bed.gz"
OMNI_BW = (f"{X}/atac_omniatac/caper_work/atac/70bfc7e8-3760-496f-bd8e-5a4bc9e02b51/"
           "call-macs2_signal_track_pooled/execution/rep.pooled.fc.signal.bigwig")
CHIP_BW = f"{X}/data/293T-con1.R1.srt.nodup.pval.signal.bigwig"
TSS = f"{X}/atac_omniatac/genome/files/tss__ENCFF766FGL.bed.gz"
HOMER_DESC = "/nas/longleaf/rhel9/apps/homer/5.1/data/accession/human.description"
BLACKLIST = f"{X}/downstream/cache/hg38-blacklist.v2.bed.gz"
COBIND = ["STAG2", "ZNF143", "MAZ"]  # RAD21 / SMC3 are not in the panel

# ---------------------------------------------------------------- bins
bi = pd.read_csv(f"{a.counts}/bin_index.tsv", sep="\t")
OFF = dict(zip(bi.chrom, bi.offset))
N = int(bi.nbins.sum())
chrom_of = np.repeat(bi.chrom.values, bi.nbins.values)
start_of = (np.arange(N) - np.repeat(bi.offset.values, bi.nbins.values)) * BIN


def read_bed(path, ncol=3):
    op = gzip.open if path.endswith(".gz") else open
    rows = []
    with op(path, "rt") as fh:
        for ln in fh:
            if ln.startswith(("#", "track", "browser")):
                continue
            f = ln.rstrip("\n").split("\t")
            rows.append(f[:ncol])
    d = pd.DataFrame(rows, columns=["chrom", "start", "end"] + [f"c{i}" for i in range(3, ncol)])
    d["start"] = d.start.astype(int)
    d["end"] = d.end.astype(int)
    return d[d.chrom.isin(OFF)]


def bed_to_mask(d, pad=0):
    m = np.zeros(N, bool)
    s = np.maximum(d.start.values - pad, 0) // BIN
    e = (d.end.values + pad - 1) // BIN
    o = d.chrom.map(OFF).values
    nb = bi.set_index("chrom").nbins
    e = np.minimum(e, d.chrom.map(nb).values - 1)
    ln = e - s + 1
    idx = np.repeat(o + s, ln) + (np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln))
    m[idx] = True
    return m


bulk = {k: read_bed(v) for k, v in BULK.items()}
bulk_masks = {k: bed_to_mask(v, 500) for k, v in bulk.items()}
bulk_union = np.logical_or.reduce(list(bulk_masks.values()))
truth = bed_to_mask(bulk["majority2of3"], 0)
atac = bed_to_mask(read_bed(ATAC_UNION), 0)
black = bed_to_mask(read_bed(BLACKLIST), 0)

tss = pd.read_csv(TSS, sep="\t", header=None, names=["chrom", "start", "end", "gene", "s", "strand"])
tss["ensg"] = tss.gene.str.split(".").str[0]
desc = pd.read_csv(HOMER_DESC, sep="\t", dtype=str, usecols=["Ensembl", "name", "type"]).dropna(subset=["Ensembl"])
desc = desc.drop_duplicates("Ensembl").set_index("Ensembl")
tss["symbol"] = tss.ensg.map(desc["name"])
tss["type"] = tss.ensg.map(desc["type"])
n_tss_all = len(tss)
type_counts = tss["type"].fillna("unmapped").value_counts().to_dict()
# ENCFF766FGL is the ENCODE GENCODE v29 protein-coding TSS list; drop the few
# genes NCBI types as something else, keep unmapped IDs (mostly retired IDs).
tss = tss[tss["type"].isna() | (tss["type"] == "protein-coding")]
tss = tss[tss.chrom.isin(OFF)]
prom = bed_to_mask(pd.DataFrame({"chrom": tss.chrom, "start": tss.start - 1000, "end": tss.end + 1000}))
gene_at = {}
for c, s, sym, g in zip(tss.chrom, tss.start, tss.symbol, tss.ensg):
    for b in range(max(s - 1000, 0) // BIN, (s + 1000) // BIN + 1):
        gene_at.setdefault(OFF[c] + b, set()).add(sym if isinstance(sym, str) else g)

mot_df = pd.read_csv(a.motif, sep="\t", header=None, names=["chrom", "start", "end", "strand", "score", "p"])
mot_df = mot_df[mot_df.chrom.isin(OFF)]
motif = bed_to_mask(mot_df, 0)

# OmniATAC fold-change and bulk CTCF -log10 p mean per bin
def bw_bins(path):
    bw = pyBigWig.open(path)
    out = np.zeros(N, np.float32)
    chroms = bw.chroms()
    for c, size, nb, o in zip(bi.chrom, bi["size"], bi.nbins, bi.offset):
        if c not in chroms:
            continue
        full = nb - 1
        if full > 0:
            v = bw.stats(c, 0, full * BIN, nBins=full, type="mean")
            out[o:o + full] = [x if x is not None else 0 for x in v]
        v = bw.stats(c, full * BIN, min(size, chroms[c]), type="mean")[0]
        out[o + full] = v or 0
    return out


omni = bw_bins(OMNI_BW)
chip = bw_bins(CHIP_BW)

# ---------------------------------------------------------------- counts
stats = pd.read_csv(f"{a.counts}/tf_stats.tsv", sep="\t")
tfs = list(stats.tf)
raw = sp.load_npz(f"{a.counts}/raw.npz").tocsr()
ded = sp.load_npz(f"{a.counts}/dedup.npz").tocsr()
cel = sp.load_npz(f"{a.counts}/cells.npz").tocsr()
ex = np.load(f"{a.counts}/ctcf_extra.npz", allow_pickle=True)
cellmax = ex["cellmax"].item().toarray().ravel().astype(float)
one = ex["one_bp"].item().toarray().ravel().astype(float)
ic = tfs.index("CTCF")
others = [i for i in range(len(tfs)) if i != ic]
others_nc = [i for i in others if tfs[i] not in COBIND]
tot = np.asarray(raw.sum(1)).ravel().astype(float)
c = raw[ic].toarray().ravel().astype(float)
c_ded = ded[ic].toarray().ravel().astype(float)
c_cells = cel[ic].toarray().ravel().astype(float)
Nc = tot[ic]
cpm = c / Nc * 1e6


def background(idx):
    pooled = np.asarray(raw[idx].sum(0)).ravel().astype(float)
    lam_pool = pooled * Nc / tot[idx].sum()
    w = sp.diags(1.0 / tot[idx]) @ raw[idx]
    lam_eq = np.asarray(w.mean(0)).ravel() * Nc  # equal weight per TF
    return pooled, lam_pool, lam_eq


usable = ~black
lam_g = Nc / usable.sum()
bg = {}
for name, idx in [("all78", others), ("noCobind", others_nc)]:
    pooled, lp, le = background(idx)
    for kind, lam in [("pooled", lp), ("equalTF", le)]:
        L = np.maximum(lam, lam_g)
        lp_ = -poisson.logsf(c - 1, L) / np.log(10)  # -log10 P(X >= c)
        lp_[c == 0] = 0
        bg[f"{name}_{kind}"] = dict(lam=lam, mlog10p=lp_, log2enr=np.log2((c + 0.5) / (lam + 0.5)))


def bh(mlog10p, mask):
    q = np.ones(N)
    p = 10 ** -mlog10p[mask]
    o = np.argsort(p)
    r = p[o] * len(p) / (np.arange(len(p)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    qq = np.empty_like(p)
    qq[o] = np.minimum(r, 1)
    q[mask] = qq
    return q


for k in bg:
    bg[k]["q"] = bh(bg[k]["mlog10p"], usable)

# ATAC residual: nonparametric fit of log CTCF CPM on OmniATAC FC quantile bins
y = np.log2(cpm + 1)
xq = pd.qcut(pd.Series(np.log2(omni + 1)[usable]).rank(method="first"), 200, labels=False).values
grp = np.full(N, -1)
grp[usable] = xq
mu = pd.Series(y[usable]).groupby(xq).mean()
sd = pd.Series(y[usable]).groupby(xq).std().clip(lower=1e-3)
resid_z = np.zeros(N)
resid_z[usable] = (y[usable] - mu.loc[xq].values) / sd.loc[xq].values
corr_atac = float(np.corrcoef(np.log2(omni[usable] + 1), y[usable])[0, 1])

# ---------------------------------------------------------------- step 2 counts
MR = a.min_reads
pa = prom & atac & usable
ming = pa & ~bulk_union & (c >= MR)
ming_cell = pa & ~bulk_union & (cellmax >= MR)
tp_prom = prom & usable & truth & (c >= MR)
tp_prom_atac = pa & truth & (c >= MR)
tp_distal = ~prom & usable & truth & (c >= MR)
counts2 = {
    "promoter_bins": int((prom & usable).sum()),
    "promoter_bins_in_ATAC_union": int(pa.sum()),
    "promoter_ATAC_bulkneg(any set, pad500)": int((pa & ~bulk_union).sum()),
    f"Ming_set: promoter&ATAC&bulk-neg & pseudobulk>={MR}": int(ming.sum()),
    f"Ming_set_dedup: same with dedup reads>={MR}": int((pa & ~bulk_union & (c_ded >= MR)).sum()),
    f"Ming_set_singlecell: same with one cell>={MR} reads": int(ming_cell.sum()),
    f"promoter&ATAC&bulk-consensus & pseudobulk>={MR}": int(tp_prom_atac.sum()),
    f"promoter&any-bulk & pseudobulk>={MR}": int((pa & bulk_union & (c >= MR)).sum()),
    f"promoter&bulk-consensus & pseudobulk>={MR}": int(tp_prom.sum()),
    f"nonpromoter&bulk-consensus & pseudobulk>={MR}": int(tp_distal.sum()),
    f"genome bins pseudobulk>={MR}": int(((c >= MR) & usable).sum()),
    f"genome bins pseudobulk>={MR} & bulk-neg": int(((c >= MR) & usable & ~bulk_union).sum()),
    f"genome bins pseudobulk>={MR} & bulk-neg & promoter": int(((c >= MR) & usable & ~bulk_union & prom).sum()),
    "bulk_consensus_bins": int((truth & usable).sum()),
    "max_reads_one_cell_any_bin": int(cellmax.max()),
}
pd.Series(counts2).to_csv(f"{a.out}/step2_counts.tsv", sep="\t", header=["n_bins"])

# threshold sweep, per 1 kb bin and per whole promoter window (TSS +/-1 kb, 2-3 bins)
tw = [(OFF[ch] + np.arange(max(t0 - 1000, 0) // BIN, (t0 + 1000) // BIN + 1)) for ch, t0 in zip(tss.chrom, tss.start)]
g_c = np.array([c[w].sum() for w in tw])
g_atac = np.array([atac[w].any() for w in tw])
g_bneg = np.array([~bulk_union[w].any() for w in tw])
g_tru = np.array([truth[w].any() for w in tw])
g_ok = np.array([usable[w].all() for w in tw])
sw = []
for t in [2, 3, 5, 10, 20]:
    sw.append(dict(min_reads=t,
                   bins_prom_ATAC_bulkneg=int((pa & ~bulk_union & (c >= t)).sum()),
                   bins_prom_ATAC_bulkneg_onecell=int((pa & ~bulk_union & (cellmax >= t)).sum()),
                   bins_prom_ATAC_consensus=int((pa & truth & (c >= t)).sum()),
                   bins_genome_bulkneg=int((usable & ~bulk_union & (c >= t)).sum()),
                   bins_genome_consensus=int((usable & truth & (c >= t)).sum()),
                   genes_window_ATAC_bulkneg=int((g_ok & g_atac & g_bneg & (g_c >= t)).sum()),
                   genes_window_ATAC_consensus=int((g_ok & g_atac & g_tru & (g_c >= t)).sum())))
pd.DataFrame(sw).to_csv(f"{a.out}/step2_threshold_sweep.tsv", sep="\t", index=False)
print(pd.DataFrame(sw).to_string())

# ---------------------------------------------------------------- step 3 diagnostics
rawc = raw.tocsc()
q99 = np.array([max(np.quantile(raw[i].toarray().ravel()[usable], 0.99), 2) for i in range(len(tfs))])
groups = {"Ming_FP": ming, "TP_promoter": tp_prom, "TP_distal": tp_distal,
          "promoter_ATAC_bulkneg_lt10": pa & ~bulk_union & (c > 0) & (c < MR)}
rows = []
per_bin = []
B = bg["all78_pooled"]
for gname, m in groups.items():
    idx = np.where(m)[0]
    sub = rawc[:, idx].toarray().astype(float)
    cp = sub / tot[:, None] * 1e6
    oth = cp[others]
    high = (sub[others] >= q99[others][:, None]).sum(0)
    rk = (oth < cp[ic]).mean(0)  # fraction of other TFs with lower CPM than CTCF
    rows.append(dict(
        group=gname, n=len(idx),
        ctcf_reads_median=np.median(c[idx]),
        ctcf_cpm_median=np.median(cpm[idx]),
        other78_cpm_median=np.median(np.median(oth, 0)),
        log2_ctcf_over_pooled_median=np.median(B["log2enr"][idx]),
        frac_enriched_q01=np.mean(B["q"][idx] < 0.01),
        n_other_TFs_top1pct_median=np.median(high),
        frac_bins_top1pct_in_ge_half_of_78=np.mean(high >= 39),
        frac_other_TFs_below_CTCF_median=np.median(rk),
        motif_frac=motif[idx].mean(),
        reads_per_cell_median=np.median(c[idx] / np.maximum(c_cells[idx], 1)),
        dup_frac_median=np.median(1 - c_ded[idx] / np.maximum(c[idx], 1)),
        cellmax_median=np.median(cellmax[idx]),
        frac_1bp_entries=np.nan,
        omniATAC_fc_median=np.median(omni[idx]),
        bulkCTCF_mlog10p_median=np.median(chip[idx]),
    ))
    per_bin.append(pd.DataFrame(dict(group=gname, chrom=chrom_of[idx], start=start_of[idx],
                                     end=start_of[idx] + BIN, genes=[",".join(sorted(gene_at.get(i, []))) for i in idx],
                                     ctcf_reads=c[idx], ctcf_dedup=c_ded[idx], ctcf_cells=c_cells[idx],
                                     ctcf_cellmax=cellmax[idx], ctcf_cpm=cpm[idx],
                                     other78_median_cpm=np.median(oth, 0), n_other_top1pct=high,
                                     log2enr_pooled=B["log2enr"][idx], q_pooled=B["q"][idx],
                                     q_noCobind=bg["noCobind_pooled"]["q"][idx],
                                     q_equalTF=bg["all78_equalTF"]["q"][idx],
                                     atac_resid_z=resid_z[idx], motif=motif[idx], omni_fc=omni[idx],
                                     bulk_ctcf_mlog10p=chip[idx])))
for r, (gname, m) in zip(rows, groups.items()):
    idx = np.where(m)[0]
    r["frac_1bp_entries"] = one[idx].sum() / max(c[idx].sum(), 1)
diag = pd.DataFrame(rows)
diag.to_csv(f"{a.out}/step3_diagnostics.tsv", sep="\t", index=False)
pb = pd.concat(per_bin)
pb.to_csv(f"{a.out}/step3_bins.tsv.gz", sep="\t", index=False)

# per-TF view: mean log2 CPM in Ming FP vs TP promoter bins
tfrows = []
for i, tf in enumerate(tfs):
    r = {"tf": tf, "total_reads": int(tot[i])}
    for gname in ["Ming_FP", "TP_promoter", "TP_distal"]:
        idx = np.where(groups[gname])[0]
        r[f"mean_cpm_{gname}"] = float((rawc[i, idx].toarray() / tot[i] * 1e6).mean())
    r["genome_mean_cpm"] = 1e6 / usable.sum()
    tfrows.append(r)
tfdf = pd.DataFrame(tfrows)
for g in ["Ming_FP", "TP_promoter", "TP_distal"]:
    tfdf[f"fold_over_genome_{g}"] = tfdf[f"mean_cpm_{g}"] / tfdf.genome_mean_cpm
tfdf.to_csv(f"{a.out}/step3_per_tf_signal.tsv", sep="\t", index=False)

# ---------------------------------------------------------------- step 4 filters
def rank01(v):
    return pd.Series(v).rank(method="average").values / len(v)


scores = {
    "i_raw": cpm,
    "ii_enr_all78_pooled": bg["all78_pooled"]["mlog10p"],
    "ii_enr_all78_equalTF": bg["all78_equalTF"]["mlog10p"],
    "ii_enr_noCobind_pooled": bg["noCobind_pooled"]["mlog10p"],
    "ii_log2ratio_all78_pooled": bg["all78_pooled"]["log2enr"] * (c > 0) - 99 * (c == 0),
    "iii_atac_resid": resid_z,
    "iv_motif_x_raw": (rank01(cpm) + 1) * motif,
    "v_enr_pooled+motif": (rank01(bg["all78_pooled"]["mlog10p"]) + 1) * motif,
    "v_enr_noCobind+motif": (rank01(bg["noCobind_pooled"]["mlog10p"]) + 1) * motif,
    "v_resid+motif": (rank01(resid_z) + 1) * motif,
    "v_enr_pooled+resid": rank01(bg["all78_pooled"]["mlog10p"]) + rank01(resid_z),
}
calls = {
    f"i_raw>={MR}": c >= MR,
    "ii_enr_all78_pooled_q<0.01": bg["all78_pooled"]["q"] < 0.01,
    f"ii_enr_all78_pooled_q<0.01&raw>={MR}": (bg["all78_pooled"]["q"] < 0.01) & (c >= MR),
    "ii_enr_all78_equalTF_q<0.01": bg["all78_equalTF"]["q"] < 0.01,
    "ii_enr_noCobind_pooled_q<0.01": bg["noCobind_pooled"]["q"] < 0.01,
    f"iii_atac_resid_z>=2&raw>={MR}": (resid_z >= 2) & (c >= MR),
    f"iv_motif&raw>={MR}": motif & (c >= MR),
    "v_enr_pooled_q<0.01&motif": (bg["all78_pooled"]["q"] < 0.01) & motif,
    "v_enr_noCobind_q<0.01&motif": (bg["noCobind_pooled"]["q"] < 0.01) & motif,
    f"v_resid_z>=2&motif&raw>={MR}": (resid_z >= 2) & motif & (c >= MR),
    f"v_enr_pooled_q<0.01&resid_z>=2": (bg["all78_pooled"]["q"] < 0.01) & (resid_z >= 2),
}
evalable = usable & ~(bulk_union & ~truth)  # drop bins only some bulk sets call
universes = {"genome": evalable, "promoter": evalable & prom, "ATAC_union": evalable & atac}
K = int(((c >= MR) & evalable).sum())
met = []
for sname, s in scores.items():
    r = {"score": sname}
    for uname, u in universes.items():
        yt = truth[u]
        r[f"AUROC_{uname}"] = roc_auc_score(yt, s[u])
        r[f"AUPRC_{uname}"] = average_precision_score(yt, s[u])
        r[f"base_rate_{uname}"] = yt.mean()
    top = np.argsort(-s[evalable], kind="stable")[:K]
    r[f"precision_top{K}"] = truth[evalable][top].mean()
    met.append(r)
met = pd.DataFrame(met)
callrows = []
for cname, m in calls.items():
    r = {"call_rule": cname}
    for uname, u in universes.items():
        mm = m & u
        r[f"n_calls_{uname}"] = int(mm.sum())
        r[f"precision_{uname}"] = truth[mm].mean() if mm.any() else np.nan
        r[f"recall_{uname}"] = (mm & truth).sum() / (truth & u).sum()
    r["Ming_FP_removed_frac"] = 1 - (m & ming).sum() / ming.sum()
    r[f"TP_promoter_raw>={MR}_kept_frac"] = (m & tp_prom).sum() / tp_prom.sum()
    callrows.append(r)
callsdf = pd.DataFrame(callrows)
met.to_csv(f"{a.out}/filter_metrics_ranking.tsv", sep="\t", index=False)
callsdf.to_csv(f"{a.out}/filter_metrics_calls.tsv", sep="\t", index=False)

info = dict(tfs=tfs, cobinders_excluded=COBIND, n_tss_file=n_tss_all, tss_types=type_counts,
            n_tss_used=int(len(tss)), corr_log_ctcf_vs_log_atac=corr_atac, lambda_genome=lam_g,
            n_motif_hits=int(len(mot_df)), motif_bin_frac=float(motif[usable].mean()),
            topK=K, q99=dict(zip(tfs, q99.tolist())))
json.dump(info, open(f"{a.out}/run_info.json", "w"), indent=1, default=float)

# save small arrays for plotting
np.savez_compressed(f"{a.out}/plot_arrays.npz", c=c, prom=prom, atac=atac, truth=truth,
                    bulk_union=bulk_union, motif=motif, omni=omni, chip=chip, resid_z=resid_z,
                    lam_pool=bg["all78_pooled"]["lam"], q_pool=bg["all78_pooled"]["q"],
                    evalable=evalable, ming=ming, tp_prom=tp_prom, tp_distal=tp_distal)
print(pd.Series(counts2))
print(diag.T)
print(met.round(3).to_string())
print(callsdf.round(3).to_string())

# PR curves for the main scores
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
show = ["i_raw", "ii_enr_all78_pooled", "ii_enr_noCobind_pooled", "iii_atac_resid",
        "iv_motif_x_raw", "v_enr_pooled+motif"]
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
for ax, (uname, u) in zip(axs, universes.items()):
    for sname in show:
        pr, rc, _ = precision_recall_curve(truth[u], scores[sname][u])
        ap_ = met.set_index("score").loc[sname, f"AUPRC_{uname}"]
        ax.plot(rc, pr, lw=1.4, label=f"{sname} (AP {ap_:.2f})")
    ax.axhline(truth[u].mean(), color="grey", ls=":", lw=1)
    ax.set_title(f"{uname} bins (n={u.sum():,}, pos={truth[u].sum():,})")
    ax.set_xlabel("recall of bulk CTCF consensus bins")
    ax.set_ylabel("precision")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{a.out}/fig_pr_curves.png", dpi=150)
