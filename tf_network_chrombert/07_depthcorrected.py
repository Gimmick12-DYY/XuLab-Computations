"""A3: depth/activity-corrected ChromBERT-style encoding on pooled units.

Raw pmat pseudo-bulk counts on hg38-lifted bins are pooled into units
(ChromHMM-18 segments, 5 kb or 10 kb windows; a bin goes to the unit holding
its midpoint). Per unit, the shared activity/depth baseline is removed with the
compartment enrichment transform (tf_complex compartment_rpkm_correlation.py
--transform enrichment): CPM per TF, then each unit / its across-TF mean
(observed / expected).

Status on the corrected values: threshold = 10th percentile over units that
overlap the TF's own MACS2 peaks (q<=0.05; top 2,000 by p if <500 such peaks);
>= threshold and > 0 -> tertiles 3/4/5; 0 < value < threshold -> halves 1/2;
0 -> 1. Units with >= 3 positive TFs are kept. TF x TF Spearman (statuses) and
Jaccard (positive), plus a SpQN variant of the Spearman matrix (cell count
covariate; tf_complex/scripts/tf_complexes.spqn).

Usage: python 07_depthcorrected.py <unit: chromhmm|5kb|10kb>
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/tf_complex/scripts")
from tfnet_common import *  # noqa
from tf_complexes import spqn  # noqa

UNIT = sys.argv[1]
MIN_Q_PEAKS, FALLBACK_TOPN, MIN_POS = 500, 2000, 3
rng = np.random.default_rng(3)
out = f"{OUT}/A3_depthcorrected/{UNIT}"
os.makedirs(out, exist_ok=True)

bins, counts = load_counts()
tfs = list(counts.columns)
cells = tf_cells()
C = counts.to_numpy(dtype=np.float64)
mid = ((bins.start + bins.end) // 2).to_numpy()

# ---- units
if UNIT == "chromhmm":
    hmm = read_bed3(PATHS["chromhmm"], extra=[3]).rename(columns={3: "state"})
    hmm = hmm.sort_values(["chrom", "start"]).reset_index(drop=True)
    uid = np.full(len(bins), -1)
    for c, idx in bins.groupby("chrom").indices.items():
        h = hmm[hmm.chrom == c]
        if h.empty:
            continue
        j = np.searchsorted(h.start.to_numpy(), mid[idx], side="right") - 1
        ok = j >= 0
        ok[ok] = h.end.to_numpy()[j[ok]] > mid[idx][ok]
        uid[idx[ok]] = h.index.to_numpy()[j[ok]]
    units = hmm
else:
    w = {"5kb": 5000, "10kb": 10000}[UNIT]
    key = bins.chrom + ":" + (mid // w).astype(str)
    codes, uniq = pd.factorize(key)
    uid = codes
    units = pd.DataFrame({"chrom": [u.split(":")[0] for u in uniq],
                          "start": [int(u.split(":")[1]) * w for u in uniq]})
    units["end"] = units.start + w
keep_b = uid >= 0
nU = len(units)
U = np.zeros((nU, C.shape[1]))
np.add.at(U, uid[keep_b], C[keep_b])
has = U.sum(1) > 0
U, units = U[has], units[has].reset_index(drop=True)
print(f"{UNIT}: {len(units):,} units with reads (from {keep_b.sum():,} bins)", flush=True)

# ---- enrichment transform (as compartment_rpkm_correlation.py --transform enrichment)
cpm = U / U.sum(0) * 1e6
mu = cpm.mean(1, keepdims=True)
mu[mu == 0] = 1.0
X = cpm / mu

# ---- status
status = np.ones(X.shape, dtype=np.int8)
rows = []
for j, tf in enumerate(tfs):
    pk = pd.read_csv(PATHS["macs"].format(tf=tf), sep="\t", header=None, usecols=[0, 1, 2, 7, 8])
    pk.columns = ["chrom", "start", "end", "mlog10p", "mlog10q"]
    sel = pk[pk.mlog10q >= -np.log10(0.05)]
    mode = "q<=0.05"
    if len(sel) < MIN_Q_PEAKS:
        sel, mode = pk.nlargest(FALLBACK_TOPN, "mlog10p"), f"top{FALLBACK_TOPN}_by_p"
    present = overlaps_any(units, merge_intervals(sel))
    x = X[:, j]
    thr = float(np.percentile(x[present], 10)) if present.any() else np.nan
    thr_used = thr if np.isfinite(thr) and thr > 0 else x[x > 0].min()
    pos = (x >= thr_used) & (x > 0)
    t1, t2 = np.quantile(x[pos], [1 / 3, 2 / 3])
    s = np.ones(len(x), dtype=np.int8)
    s[pos] = 3 + (x[pos] > t1) + (x[pos] > t2)
    low = (x > 0) & ~pos
    if low.any():
        s[low & (x > np.median(x[low]))] = 2
    status[:, j] = s
    rows.append(dict(TF=tf, n_cells=int(cells[tf]), macs_mode=mode, n_present_units=int(present.sum()),
                     frac_present_zero=float((x[present] == 0).mean()) if present.any() else np.nan,
                     threshold=thr, zero_threshold=bool(not (np.isfinite(thr) and thr > 0)),
                     n_positive=int(pos.sum())))
info = pd.DataFrame(rows)
info.to_csv(f"{out}/tf_thresholds.tsv", sep="\t", index=False, float_format="%.4g")
n_zero = int(info.zero_threshold.sum())
print(f"zero-threshold TFs: {n_zero}/{len(tfs)}", flush=True)

npos = (status >= 3).sum(1)
mask = npos >= MIN_POS
S = status[mask]
units[mask].assign(npos=npos[mask]).to_csv(f"{out}/cobound_units.tsv.gz", sep="\t", index=False)

enr = pd.read_csv(PATHS["enrich"], sep="\t", index_col=0)
enr.index = enr.index.str.upper(); enr.columns = enr.columns.str.upper()
enr = enr.loc[tfs, tfs].to_numpy()
logc = np.log10(np.array([cells[t] for t in tfs], float))
depth = np.array([cells[t] for t in tfs], float)

COMPLEXES = {"PRC2": ["EZH2", "MTF2"], "MAZ/ZNF143": ["MAZ", "ZNF143"], "cohesin": ["CTCF", "STAG2"],
             "NuRD": ["RBBP4", "RBBP7", "MBD3"]}
COLLAPSED = {"WIZ/ZNF644": ["WIZ", "ZNF644"], "FOXK1/MLX": ["FOXK1", "MLX"], "DR1/POGK/ZNF746": ["DR1", "POGK", "ZNF746"]}


def pairs_with_pct(M, groups):
    bg = upper(M); bg = bg[~np.isnan(bg)]
    res = {}
    for k, mem in groups.items():
        ix = [tfs.index(m) for m in mem]
        for a in range(len(ix)):
            for b in range(a + 1, len(ix)):
                v = float(M[ix[a], ix[b]])
                res[f"{mem[a]}-{mem[b]}"] = [round(v, 4), round(100 * float((bg < v).mean()), 1)]
    return res


def mantel(A, B, nperm=1000):
    ua, ub = upper(A), upper(B)
    ok = ~(np.isnan(ua) | np.isnan(ub))
    r = spearmanr(ua[ok], ub[ok]).correlation
    ge = 0
    for _ in range(nperm):
        o = rng.permutation(A.shape[0])
        up = upper(np.asarray(A)[np.ix_(o, o)])
        k = ~(np.isnan(up) | np.isnan(ub))
        ge += spearmanr(up[k], ub[k]).correlation >= r
    return round(float(r), 4), round((ge + 1) / (nperm + 1), 4)


sp = spearman_from_status(S)
jc = jaccard(S >= 3)
sq = spqn(np.nan_to_num(sp, nan=0.0), depth)
mats = {"spearman": sp, "spearman_spqn": sq, "jaccard": jc}
report = dict(unit=UNIT, n_units=int(len(units)), n_cobound=int(mask.sum()), zero_threshold_TFs=n_zero,
              zero_threshold_list=info.loc[info.zero_threshold, "TF"].tolist())
for name, M in mats.items():
    write_matrix(M, tfs, f"{out}/{name}.tsv")
    if name == "jaccard":
        clustered_heatmap(M, tfs, f"{out}/{name}.png", f"A3 {UNIT}: Jaccard positive ({mask.sum():,} units)",
                          vmin=0, vmax=float(np.nanpercentile(upper(M), 99)), cmap="Reds", cells=cells)
    else:
        clustered_heatmap(M, tfs, f"{out}/{name}.png", f"A3 {UNIT}: {name} ({mask.sum():,} units)",
                          vmin=None, cells=cells)
    u = upper(M); u = u[~np.isnan(u)]
    iu = np.triu_indices(len(tfs), 1)
    top = pd.DataFrame({"TF1": np.array(tfs)[iu[0]], "TF2": np.array(tfs)[iu[1]], "value": M[iu],
                        "enrichment_corrected": enr[iu]}).sort_values("value", ascending=False)
    top.to_csv(f"{out}/{name}_pairs.tsv", sep="\t", index=False, float_format="%.4f")
    report[name] = dict(
        background=dict(median=round(float(np.median(u)), 4), p90=round(float(np.percentile(u, 90)), 4),
                        p95=round(float(np.percentile(u, 95)), 4)),
        complexes=pairs_with_pct(M, COMPLEXES), collapsed=pairs_with_pct(M, COLLAPSED),
        hub_bias_vs_log10cells=round(float(spearmanr(offdiag_mean(M), logc).correlation), 4),
        top20=top.head(20)[["TF1", "TF2", "value"]].round(3).values.tolist(),
        mantel_vs_enrichment=mantel(M, enr))
report["enrichment_matrix_reference"] = dict(
    complexes=pairs_with_pct(enr, COMPLEXES), collapsed=pairs_with_pct(enr, COLLAPSED),
    hub_bias_vs_log10cells=round(float(spearmanr(offdiag_mean(enr), logc).correlation), 4))
json.dump(report, open(f"{out}/A3_report.json", "w"), indent=1, default=float)
print(json.dumps(report, indent=1, default=float))
