#!/usr/bin/env python
"""Multi-TF hub cores vs CTCF promoter false positives, and per-TF enrichment
over the other-TF background at each core.

For each core and TF t: r_t = reads in the bins overlapping the core;
lambda_t = (reads of the other 78 TFs there) * N_t / N_others, floored at the
genome-average rate for that many bins; Poisson P(X >= r_t), BH over all
core x TF tests. A TF passes the background filter if q < 0.05.
"""
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import poisson

O = "/work/users/d/y/dyy12/XuLab/results_293T_analysis/ctcf_promoter_fp"
ap = argparse.ArgumentParser()
ap.add_argument("--counts", default=f"{O}/counts")
ap.add_argument("--cores", default=f"{O}/hub_cores/hub_cores_ge10tfs_fallback.bed")
ap.add_argument("--res", required=True, help="results_minreadsN folder (for Ming set / bulk masks)")
ap.add_argument("--out", default=f"{O}/hub_cores")
ap.add_argument("--min-raw", type=int, default=3)
a = ap.parse_args()
BIN = 1000

bi = pd.read_csv(f"{a.counts}/bin_index.tsv", sep="\t")
OFF = dict(zip(bi.chrom, bi.offset))
tfs = list(pd.read_csv(f"{a.counts}/tf_stats.tsv", sep="\t").tf)
raw = sp.load_npz(f"{a.counts}/raw.npz").tocsc()
tot = np.asarray(raw.sum(1)).ravel().astype(float)
arr = np.load(f"{a.res}/plot_arrays.npz")
ming, truth, bulk_union, motif, evalable = (arr[k] for k in ["ming", "truth", "bulk_union", "motif", "evalable"])

cores = pd.read_csv(a.cores, sep="\t", header=None, names=["chrom", "start", "end", "id", "n_tfs"])
cores = cores.drop_duplicates(["chrom", "start", "end"]).reset_index(drop=True)
bins = [OFF[r.chrom] + np.arange(r.start // BIN, (r.end - 1) // BIN + 1) for r in cores.itertuples()]
cores["n_bins"] = [len(b) for b in bins]
cores["ming_fp_bins"] = [int(ming[b].sum()) for b in bins]
cores["bulk_consensus"] = [bool(truth[b].any()) for b in bins]
cores["bulk_any_pad500"] = [bool(bulk_union[b].any()) for b in bins]
cores["ctcf_motif"] = [bool(motif[b].any()) for b in bins]

R = np.vstack([np.asarray(raw[:, b].sum(1)).ravel() for b in bins]).astype(float)  # cores x TFs
allr = R.sum(1, keepdims=True)
bg = allr - R
Nbg = tot.sum() - tot
lam = bg * tot[None, :] / Nbg[None, :]
lam_floor = tot[None, :] / bi.nbins.sum() * cores.n_bins.values[:, None]
L = np.maximum(lam, lam_floor)
mlp = -poisson.logsf(R - 1, L) / np.log(10)
mlp[R == 0] = 0
p = 10 ** -mlp.ravel()
o = np.argsort(p)
q = p[o] * len(p) / (np.arange(len(p)) + 1)
q = np.minimum.accumulate(q[::-1])[::-1]
Q = np.empty_like(p)
Q[o] = np.minimum(q, 1)
Q = Q.reshape(R.shape)
fold = (R + 0.5) / (lam + 0.5)
raw_pass = R >= a.min_raw
enr_pass = (Q < 0.05) & raw_pass
# core-specific: fold must also be >= 2x the TF's own median fold over all cores,
# so a TF that is generally strong at HOT promoters does not pass everywhere
rel = fold / np.median(fold, 0, keepdims=True)
spec_pass = enr_pass & (rel >= 2)
ic = tfs.index("CTCF")
cores["n_TF_core_specific"] = spec_pass.sum(1)
cores["TFs_core_specific"] = [";".join(tfs[j] for j in np.argsort(-rel[i]) if spec_pass[i, j]) for i in range(len(cores))]
cores["n_TF_raw_pass"] = raw_pass.sum(1)
cores["n_TF_enriched"] = enr_pass.sum(1)
cores["CTCF_reads"] = R[:, ic]
cores["CTCF_fold_vs_others"] = fold[:, ic]
cores["CTCF_q"] = Q[:, ic]
cores["CTCF_motif_and_raw"] = cores.ctcf_motif & raw_pass[:, ic]
cores["TFs_enriched"] = [";".join(f"{tfs[j]}({fold[i, j]:.1f}x)" for j in np.argsort(-fold[i]) if enr_pass[i, j])
                         for i in range(len(cores))]
cores.to_csv(f"{a.out}/hub_cores_tf_filter.tsv", sep="\t", index=False)
pd.DataFrame(R, columns=tfs).assign(id=cores.id).to_csv(f"{a.out}/hub_cores_tf_reads.tsv", sep="\t", index=False)

summ = {
    "n_cores": len(cores),
    "cores_with_Ming_FP_bin": int((cores.ming_fp_bins > 0).sum()),
    "Ming_FP_bins_total": int(ming.sum()),
    "Ming_FP_bins_in_cores": int(cores.ming_fp_bins.sum()),
    "cores_bulk_CTCF_consensus": int(cores.bulk_consensus.sum()),
    "cores_bulk_CTCF_any_pad500": int(cores.bulk_any_pad500.sum()),
    "cores_bulk_negative": int((~cores.bulk_any_pad500).sum()),
    "cores_with_CTCF_motif": int(cores.ctcf_motif.sum()),
    f"cores_>=5_TFs_raw>={a.min_raw}": int((cores.n_TF_raw_pass >= 5).sum()),
    "cores_>=5_TFs_enriched_q<0.05": int((cores.n_TF_enriched >= 5).sum()),
    "cores_>=1_TF_enriched": int((cores.n_TF_enriched >= 1).sum()),
    "median_TFs_enriched_per_core": float(cores.n_TF_enriched.median()),
    "cores_>=5_TFs_core_specific": int((cores.n_TF_core_specific >= 5).sum()),
    "median_TFs_core_specific_per_core": float(cores.n_TF_core_specific.median()),
    "CTCF_enriched_cores": int(enr_pass[:, ic].sum()),
    "CTCF_motif&raw_cores": int(cores.CTCF_motif_and_raw.sum()),
}
rec = pd.DataFrame({"tf": tfs, "cores_raw_pass": raw_pass.sum(0), "cores_enriched": enr_pass.sum(0),
                    "cores_core_specific": spec_pass.sum(0), "median_fold_vs_others": np.median(fold, 0)})
rec.sort_values("cores_enriched", ascending=False).to_csv(f"{a.out}/hub_cores_tf_recurrence.tsv", sep="\t", index=False)
print(rec.sort_values("cores_enriched", ascending=False).head(15).to_string())
pd.Series(summ).to_csv(f"{a.out}/hub_cores_summary.tsv", sep="\t", header=["value"])
print(pd.Series(summ).to_string())
print(cores.head(10)[["id", "chrom", "start", "end", "n_tfs", "n_TF_raw_pass", "n_TF_enriched", "bulk_any_pad500",
                      "n_TF_core_specific", "CTCF_reads", "CTCF_fold_vs_others", "TFs_core_specific"]].to_string())
