"""Analysis A: ChromBERT-style 5-level status encoding of raw pseudo-bulk signal
and TF x TF Spearman / Jaccard networks over co-bound bins.

Status per TF over pmat bins (CPM of raw pseudo-bulk counts):
  threshold = 10th percentile of CPM over bins overlapping the TF's own MACS peaks
  CPM >= threshold (and > 0): tertiles -> 3/4/5
  0 < CPM < threshold: lower/upper half -> 1/2 ;  CPM == 0 -> 1
Co-bound bins: >= 3 TFs positive (status >= 3). A2: also OmniATAC-open.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfnet_common import *  # noqa

MIN_Q_PEAKS = 500        # fewer q<=0.05 MACS peaks -> fall back to top-N by p
FALLBACK_TOPN = 2000
MIN_POS = 3
rng = np.random.default_rng(1)

out = os.environ.get("TFNET_A_OUT", f"{OUT}/A_encoding")
os.makedirs(out, exist_ok=True)
bins, counts = load_counts()
tfs = list(counts.columns)
cells = tf_cells()
C = counts.to_numpy(dtype=np.float64)
cpm = C / C.sum(0) * 1e6
print(f"bins {len(bins)}  TFs {len(tfs)}", flush=True)

# ---- per-TF peak-present bins from the lab's MACS2 fragment peaks
status = np.ones(C.shape, dtype=np.int8)
rows = []
for j, tf in enumerate(tfs):
    path = PATHS["macs"].format(tf=tf)
    pk = pd.read_csv(path, sep="\t", header=None, usecols=[0, 1, 2, 7, 8])
    pk.columns = ["chrom", "start", "end", "mlog10p", "mlog10q"]
    sel = pk[pk["mlog10q"] >= -np.log10(0.05)]
    mode = "q<=0.05"
    if len(sel) < MIN_Q_PEAKS:
        sel = pk.nlargest(FALLBACK_TOPN, "mlog10p")
        mode = f"top{FALLBACK_TOPN}_by_p"
    present = overlaps_any(bins, merge_intervals(sel))
    x = cpm[:, j]
    xp = x[present]
    thr = np.percentile(xp, 10) if present.sum() else np.nan
    if not np.isfinite(thr) or thr <= 0:
        thr_used = x[x > 0].min()
    else:
        thr_used = thr
    pos = (x >= thr_used) & (x > 0)
    t1, t2 = np.quantile(x[pos], [1 / 3, 2 / 3])
    s = np.ones(len(x), dtype=np.int8)
    s[pos] = 3 + (x[pos] > t1).astype(np.int8) + (x[pos] > t2).astype(np.int8)
    low = (x > 0) & ~pos
    if low.any():
        med = np.median(x[low])
        s[low & (x > med)] = 2
    status[:, j] = s
    rows.append(dict(TF=tf, n_cells=int(cells[tf]), macs_mode=mode, n_macs_peaks=len(sel),
                     n_present_bins=int(present.sum()), frac_present_zero=float((xp == 0).mean()) if len(xp) else np.nan,
                     threshold_cpm=thr, threshold_used=thr_used, n_positive=int(pos.sum()),
                     **{f"n_status{k}": int((s == k).sum()) for k in range(1, 6)}))
    print(tf, mode, len(sel), int(present.sum()), f"thr={thr:.3g}", int(pos.sum()), flush=True)
info = pd.DataFrame(rows)
info.to_csv(f"{out}/tf_thresholds.tsv", sep="\t", index=False)

# ---- bin annotations used here and in Analysis B
npos = (status >= 3).sum(1)
bins["npos"] = npos
bins["omni_open"] = overlaps_any(bins, merge_intervals(read_bed3(PATHS["omni"])))
hmm = read_bed3(PATHS["chromhmm"], extra=[3]).rename(columns={3: "state"})
mid = ((bins["start"] + bins["end"]) // 2).to_numpy()
state = np.array(["NA"] * len(bins), dtype=object)
for c, idx in bins.groupby("chrom").indices.items():
    h = hmm[hmm.chrom == c].sort_values("start")
    if h.empty:
        continue
    j = np.searchsorted(h["start"].to_numpy(), mid[idx], side="right") - 1
    ok = (j >= 0)
    ok[ok] = h["end"].to_numpy()[j[ok]] > mid[idx][ok]
    state[idx[ok]] = h["state"].to_numpy()[j[ok]]
bins["chromhmm"] = state
bins["chromhmm_group"] = [CHROMHMM_GROUPS.get(s, "NA") for s in state]
tss = read_bed3(PATHS["tss"])
tss["p"] = tss["start"]
dist = np.full(len(bins), np.nan)
for c, idx in bins.groupby("chrom").indices.items():
    t = np.sort(tss.loc[tss.chrom == c, "p"].to_numpy())
    if len(t) == 0:
        continue
    k = np.searchsorted(t, mid[idx])
    d1 = np.abs(mid[idx] - t[np.clip(k - 1, 0, len(t) - 1)])
    d2 = np.abs(mid[idx] - t[np.clip(k, 0, len(t) - 1)])
    dist[idx] = np.minimum(d1, d2)
bins["dist_tss"] = dist
bins.to_csv(f"{out}/bins_annotated.tsv.gz", sep="\t", index=False)
np.savez_compressed(f"{out}/status.npz", status=status, tfs=np.array(tfs, dtype=object))

# ---- networks
enr = pd.read_csv(PATHS["enrich"], sep="\t", index_col=0)
enr.index = enr.index.str.upper(); enr.columns = enr.columns.str.upper()
enr = enr.loc[tfs, tfs].to_numpy()
logc = np.log10(np.array([cells[t] for t in tfs], dtype=float))

COMPLEXES = {"PRC2 EZH2/MTF2": ["EZH2", "MTF2"], "MAZ/ZNF143": ["MAZ", "ZNF143"],
             "cohesin CTCF/STAG2": ["CTCF", "STAG2"], "NuRD RBBP4/RBBP7/MBD3": ["RBBP4", "RBBP7", "MBD3"]}
COLLAPSED = {"WIZ/ZNF644": ["WIZ", "ZNF644"], "FOXK1/MLX": ["FOXK1", "MLX"],
             "DR1/POGK/ZNF746": ["DR1", "POGK", "ZNF746"]}


def pair_vals(M, members):
    ix = [tfs.index(m) for m in members]
    out_ = {}
    for a in range(len(ix)):
        for b in range(a + 1, len(ix)):
            out_[f"{members[a]}-{members[b]}"] = float(M[ix[a], ix[b]])
    return out_


def mantel(A, B, nperm=1000):
    ua, ub = upper(A), upper(B)
    ok = ~(np.isnan(ua) | np.isnan(ub))
    r = spearmanr(ua[ok], ub[ok]).correlation
    rp = pearsonr(ua[ok], ub[ok])[0]
    n = A.shape[0]; ge = 0
    for _ in range(nperm):
        o = rng.permutation(n)
        up = upper(np.asarray(A)[np.ix_(o, o)])
        ok2 = ~(np.isnan(up) | np.isnan(ub))
        ge += spearmanr(up[ok2], ub[ok2]).correlation >= r
    return r, rp, (ge + 1) / (nperm + 1)


def bg_summary(M):
    u = upper(M); u = u[~np.isnan(u)]
    return dict(median=float(np.median(u)), p05=float(np.percentile(u, 5)), p95=float(np.percentile(u, 95)))


report = {}
enr_hub = spearmanr(offdiag_mean(enr), logc).correlation
for variant, mask in (("A1_cobound", npos >= MIN_POS), ("A2_cobound_open", (npos >= MIN_POS) & bins["omni_open"].to_numpy())):
    S = status[mask]
    sp = spearman_from_status(S)
    jc = jaccard(S >= 3)
    write_matrix(sp, tfs, f"{out}/{variant}_spearman.tsv")
    write_matrix(jc, tfs, f"{out}/{variant}_jaccard.tsv")
    clustered_heatmap(sp, tfs, f"{out}/{variant}_spearman.png",
                      f"{variant}: Spearman of 5-level status ({mask.sum():,} bins)", cells=cells)
    clustered_heatmap(jc, tfs, f"{out}/{variant}_jaccard.png",
                      f"{variant}: Jaccard positive ({mask.sum():,} bins)", vmin=0, vmax=max(0.3, np.nanpercentile(upper(jc), 99)),
                      cmap="Reds", cells=cells)
    rep = dict(n_bins=int(mask.sum()), background_spearman=bg_summary(sp), background_jaccard=bg_summary(jc))
    for name, M in (("spearman", sp), ("jaccard", jc), ("enrichment_corrected", enr)):
        rep[f"complexes_{name}"] = {k: pair_vals(M, v) for k, v in COMPLEXES.items()}
        rep[f"collapsed_{name}"] = {k: pair_vals(M, v) for k, v in COLLAPSED.items()}
    rep["hub_bias_spearman_meanr_vs_log10cells"] = dict(
        spearman=float(spearmanr(offdiag_mean(sp), logc).correlation),
        jaccard=float(spearmanr(offdiag_mean(jc), logc).correlation),
        enrichment_corrected=float(enr_hub))
    iu = np.triu_indices(len(tfs), 1)
    top = pd.DataFrame({"TF1": np.array(tfs)[iu[0]], "TF2": np.array(tfs)[iu[1]],
                        "spearman": sp[iu], "jaccard": jc[iu], "enrichment_corrected": enr[iu]})
    top = top.sort_values("spearman", ascending=False)
    top.to_csv(f"{out}/{variant}_pairs.tsv", sep="\t", index=False, float_format="%.4f")
    rep["top20_spearman"] = top.head(20)[["TF1", "TF2", "spearman", "jaccard", "enrichment_corrected"]].round(3).values.tolist()
    rep["top20_jaccard"] = top.sort_values("jaccard", ascending=False).head(20)[["TF1", "TF2", "jaccard", "spearman"]].round(3).values.tolist()
    m_sp = mantel(sp, enr); m_jc = mantel(jc, enr)
    rep["mantel_vs_enrichment"] = dict(spearman_matrix=dict(rho=m_sp[0], pearson=m_sp[1], p=m_sp[2]),
                                       jaccard_matrix=dict(rho=m_jc[0], pearson=m_jc[1], p=m_jc[2]))
    pd.DataFrame({"TF": tfs, "log10_cells": logc, "mean_offdiag_spearman": offdiag_mean(sp),
                  "mean_offdiag_jaccard": offdiag_mean(jc), "mean_offdiag_enrichment": offdiag_mean(enr)}
                 ).to_csv(f"{out}/{variant}_hub_bias.tsv", sep="\t", index=False, float_format="%.4f")
    report[variant] = rep
    print(variant, json.dumps(rep, indent=1, default=float), flush=True)

with open(f"{out}/A_report.json", "w") as fh:
    json.dump(report, fh, indent=1, default=float)
print("done")
