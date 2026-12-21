"""Shared helpers for the ChromBERT-style TF network analysis."""
import gzip
import os

import numpy as np
import pandas as pd

XULAB = "/work/users/d/y/dyy12/XuLab"
OUT = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/tf_network_chrombert"
SRC = "/vast/som/xujie_lab/TAGATG-293T"

PATHS = {
    "counts": os.environ.get("TFNET_COUNTS", f"{OUT}/inputs/pmat_tf_counts.tsv.gz"),
    "cells": f"{OUT}/inputs/tf_cell_counts.tsv",
    # pmat peaks are hg19; lifted to hg38 with UCSC liftOver (hg19ToHg38 chain)
    "bins_hg38": f"{OUT}/inputs/pmat_bins_hg38.bed",
    "macs": SRC + "/bigwig/macs2/TF.{tf}/TF.{tf}_peaks.narrowPeak",
    "chromhmm": f"{XULAB}/data/HEK293T_chromHMM18.bed.gz",
    "omni": f"{XULAB}/data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz",
    "tss": f"{XULAB}/atac_omniatac/genome/files/tss__ENCFF766FGL.bed.gz",
    "enrich": f"{XULAB}/tf_complex/results_compartment_enrichment_domain_sm2/tf_similarity_genome.tsv",
    "rbbp4_ourrun_edges": f"{XULAB}/cobinding/work/RBBP4_sweep_k50_i10000_s555/RBBP4.peak_edges.tsv",
    "rbbp4_ourrun_cliques": f"{XULAB}/cobinding/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv",
    "rbbp4_gold_edges": f"{XULAB}/cobinding/work/RBBP4_labconns/RBBP4.peak_edges.tsv",
    "rbbp4_gold_cliques": f"{XULAB}/cobinding/results/RBBP4_labconns/cliques.tsv",
    "rbbp4_stage2_5mb_edges": f"{XULAB}/cobinding/work/RBBP4_sweep_k50_i10000_s555_stage2_w5mb/RBBP4.peak_edges.combined.tsv",
    "ourrun_dir": f"{XULAB}/cobinding/work/ourrun_k50",
}

CHROMHMM_GROUPS = {
    "TssA": "ActiveTSS", "TssFlnk": "ActiveTSS", "TssFlnkU": "ActiveTSS", "TssFlnkD": "ActiveTSS",
    "EnhA1": "Enhancer", "EnhA2": "Enhancer", "EnhWk": "Enhancer", "EnhG1": "Enhancer", "EnhG2": "Enhancer",
    "Tx": "Transcribed", "TxWk": "Transcribed",
    "ReprPC": "PcG_Biv", "ReprPCWk": "PcG_Biv", "EnhBiv": "PcG_Biv", "TssBiv": "PcG_Biv", "BivFlnk": "PcG_Biv",
    "Het": "Het_ZNF", "ZNF/Rpts": "Het_ZNF",
    "Quies": "Quiescent",
}
POLYCOMB_STATES = {"ReprPC", "ReprPCWk", "EnhBiv", "TssBiv", "BivFlnk"}


def parse_regions(names):
    s = pd.Series(names)
    parts = s.str.extract(r"^(.+?)[:_](\d+)[-_](\d+)$")
    if parts.isna().any().any():
        bad = s[parts.isna().any(axis=1)].head(3).tolist()
        raise ValueError(f"unparsed region names, e.g. {bad}")
    return pd.DataFrame({"chrom": parts[0].values, "start": parts[1].astype(np.int64).values,
                         "end": parts[2].astype(np.int64).values})


def merge_intervals(df):
    """Sorted, merged intervals per chromosome: {chrom: (starts, ends)}."""
    out = {}
    for c, g in df.groupby("chrom", sort=False):
        g = g.sort_values("start")
        s, e = g["start"].to_numpy(), g["end"].to_numpy()
        ms, me = [s[0]], [e[0]]
        for a, b in zip(s[1:], e[1:]):
            if a <= me[-1]:
                me[-1] = max(me[-1], b)
            else:
                ms.append(a); me.append(b)
        out[c] = (np.array(ms), np.array(me))
    return out


def overlaps_any(bins, merged):
    """Boolean per bin: overlaps >=1 bp of any merged interval."""
    hit = np.zeros(len(bins), dtype=bool)
    for c, idx in bins.groupby("chrom").indices.items():
        if c not in merged:
            continue
        ms, me = merged[c]
        bs, be = bins["start"].to_numpy()[idx], bins["end"].to_numpy()[idx]
        j = np.searchsorted(ms, be, side="left") - 1
        ok = j >= 0
        hit[idx[ok]] = me[j[ok]] > bs[ok]
    return hit


class BinIndex:
    """Map arbitrary intervals to pmat bins (pmat peaks do not overlap each other)."""

    def __init__(self, bins):
        self.by = {}
        for c, idx in bins.groupby("chrom").indices.items():
            o = np.argsort(bins["start"].to_numpy()[idx])
            idx = idx[o]
            self.by[c] = (bins["start"].to_numpy()[idx], bins["end"].to_numpy()[idx], idx)

    def lookup(self, chrom, start, end):
        """Index of the bin with largest overlap (or -1)."""
        res = np.full(len(chrom), -1, dtype=np.int64)
        chrom = np.asarray(chrom); start = np.asarray(start); end = np.asarray(end)
        for c in np.unique(chrom):
            if c not in self.by:
                continue
            bs, be, bi = self.by[c]
            q = np.where(chrom == c)[0]
            qs, qe = start[q], end[q]
            j = np.searchsorted(bs, qe, side="left") - 1  # last bin starting before query end
            best = np.full(len(q), -1); bestov = np.zeros(len(q))
            for k in range(0, 3):  # check up to 3 bins back (peaks are ~400 bp)
                jj = j - k
                ok = jj >= 0
                ov = np.zeros(len(q))
                ov[ok] = np.minimum(be[jj[ok]], qe[ok]) - np.maximum(bs[jj[ok]], qs[ok])
                better = ok & (ov > 0) & (ov > bestov)
                best[better] = bi[jj[better]]; bestov[better] = ov[better]
            res[q] = best
        return res


def read_bed3(path, cols=(0, 1, 2), extra=None):
    usecols = list(cols) + ([] if extra is None else list(extra))
    df = pd.read_csv(path, sep="\t", header=None, usecols=usecols, comment="#")
    df = df.rename(columns={cols[0]: "chrom", cols[1]: "start", cols[2]: "end"})
    return df


def load_counts():
    """Raw pseudo-bulk counts on pmat bins, coordinates lifted hg19 -> hg38.
    Bins that fail liftOver are dropped (CPM is computed after dropping)."""
    df = pd.read_csv(PATHS["counts"], sep="\t")
    lift = pd.read_csv(PATHS["bins_hg38"], sep="\t", header=None, names=["chrom", "start", "end", "peak"])
    lift = lift.drop_duplicates("peak", keep=False)
    df = df.merge(lift, on="peak", how="inner")
    bins = df[["peak", "chrom", "start", "end"]].rename(columns={"peak": "peak_hg19"}).reset_index(drop=True)
    counts = df.drop(columns=["peak", "chrom", "start", "end"]).reset_index(drop=True)
    return bins, counts


def tf_cells():
    return pd.read_csv(PATHS["cells"], sep="\t").set_index("TF")["n_cells"]


def load_status(prefix=f"{OUT}/A_encoding"):
    z = np.load(f"{prefix}/status.npz", allow_pickle=True)
    bins = pd.read_csv(f"{prefix}/bins_annotated.tsv.gz", sep="\t", keep_default_na=False, na_values=[""])
    return bins, z["status"], list(z["tfs"])


# ------------------------------------------------------------------ networks

def spearman_from_status(S, nval=5):
    """Spearman (tie-corrected) of integer statuses 1..nval, columns = TFs."""
    S = np.asarray(S)
    n, p = S.shape
    R = np.empty((n, p), dtype=np.float64)
    for j in range(p):
        cnt = np.bincount(S[:, j], minlength=nval + 1)[1:]
        before = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        mid = before + (cnt + 1) / 2.0
        R[:, j] = mid[S[:, j] - 1]
    R -= R.mean(0)
    sd = np.sqrt((R ** 2).sum(0))
    sd[sd == 0] = np.nan
    C = (R.T @ R) / np.outer(sd, sd)
    return C


def onehot(S, nval=5):
    n, p = S.shape
    O = np.zeros((n, p * nval), dtype=np.float32)
    rows = np.repeat(np.arange(n), p)
    cols = (np.tile(np.arange(p), n) * nval + (S.ravel() - 1))
    O[rows, cols] = 1.0
    return O


def spearman_from_joint(G, p, nval=5):
    """Spearman for all TF pairs from joint value counts G = O^T O (p*nval square)."""
    G = G.astype(np.float64)
    n = G[:nval, :nval].sum()
    marg = np.diag(G).reshape(p, nval)
    before = np.concatenate([np.zeros((p, 1)), np.cumsum(marg, 1)[:, :-1]], 1)
    mid = before + (marg + 1) / 2.0
    W = np.zeros((p * nval, p))
    for i in range(p):
        W[i * nval:(i + 1) * nval, i] = mid[i]
    M = W.T @ G @ W / n                      # E[r_i r_j]
    mu = (marg * mid).sum(1) / n
    var = np.diag(M) - mu ** 2
    sd = np.sqrt(np.where(var > 1e-12, var, np.nan))
    return (M - np.outer(mu, mu)) / np.outer(sd, sd)


def jaccard(P):
    P = np.asarray(P, dtype=np.float64)
    inter = P.T @ P
    s = np.diag(inter)
    union = s[:, None] + s[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return inter / union


def offdiag_mean(M):
    M = np.array(M, dtype=float)
    np.fill_diagonal(M, np.nan)
    return np.nanmean(M, 1)


def upper(M):
    iu = np.triu_indices(M.shape[0], 1)
    return np.asarray(M)[iu]


def bh(p):
    p = np.asarray(p, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    o = np.argsort(pv)
    r = pv[o] * len(pv) / (np.arange(len(pv)) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    out = np.empty_like(pv); out[o] = np.minimum(r, 1)
    q[ok] = out
    return q


def clustered_heatmap(M, labels, path, title, vmin=-1, vmax=1, cmap="RdBu_r", cells=None, use_corr=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.cluster.hierarchy import linkage, leaves_list, dendrogram
    from scipy.spatial.distance import squareform
    M = np.array(M, dtype=float)
    if vmin is None:  # symmetric scale from the 99th percentile of |off-diagonal|
        lim = float(np.nanpercentile(np.abs(upper(M)), 99))
        vmin, vmax = -lim, lim
    D = 1 - (np.nan_to_num(np.corrcoef(np.nan_to_num(M)), nan=0.0) if use_corr else np.nan_to_num(M, nan=0.0))
    np.fill_diagonal(D, 0)
    D = (D + D.T) / 2
    D[D < 0] = 0
    Z = linkage(squareform(D, checks=False), "average")
    o = leaves_list(Z)
    n = len(labels)
    fig = plt.figure(figsize=(14, 12.5))
    axd = fig.add_axes([0.02, 0.1, 0.1, 0.8])
    dendrogram(Z, orientation="left", ax=axd, no_labels=True, color_threshold=0,
               above_threshold_color="#666666")
    axd.set_ylim(10 * n, 0); axd.axis("off")
    ax = fig.add_axes([0.13, 0.1, 0.68, 0.8])
    im = ax.imshow(M[np.ix_(o, o)], cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    lab = [labels[i] for i in o]
    ax.set_xticklabels(lab, rotation=90, fontsize=6); ax.set_yticklabels(lab, fontsize=6)
    ax.set_title(title, fontsize=11)
    if cells is not None:
        axb = fig.add_axes([0.815, 0.1, 0.07, 0.8], sharey=ax)
        axb.set_ylim(n - 0.5, -0.5)
        axb.barh(range(n), np.log10([cells[labels[i]] for i in o]), color="#8a8f98", height=0.8)
        axb.set_xlabel("log10 cells", fontsize=8); axb.tick_params(labelleft=False, labelsize=7)
        for s in ("top", "right"):
            axb.spines[s].set_visible(False)
    cax = fig.add_axes([0.91, 0.35, 0.015, 0.3])
    fig.colorbar(im, cax=cax)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return [labels[i] for i in o]


def write_matrix(M, labels, path):
    pd.DataFrame(M, index=labels, columns=labels).to_csv(path, sep="\t", float_format="%.4f")
