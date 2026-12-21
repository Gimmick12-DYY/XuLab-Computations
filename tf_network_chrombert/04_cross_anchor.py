"""Cross-anchor TF network on Cicero pairs.

For each pair set, anchors are mapped to pmat bins (hg38-lifted, largest overlap).
O[X,Y] = #pairs with X positive at one anchor and Y at the other (symmetrised:
Pa'Pb + Pb'Pa). Null (500 draws): keep one anchor of each pair (random end) and redraw its
partner from the same pair set's anchor bins on the same chromosome whose
distance to the kept anchor falls in the same distance bin as the real pair
(20 log-spaced bins); pairs with no candidate keep their real partner.
A whole-chromosome partner swap was tried first and rejected: it breaks local
chromatin context and called ~97% of TF pairs enriched with none depleted. log2 (O+1)/(E+1), two-sided
empirical p, BH q over the upper triangle (incl. diagonal).
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfnet_common import *  # noqa

NDRAW = int(os.environ.get("NDRAW", 500))
MIN_PAIRS = 200
rng = np.random.default_rng(11)
out = f"{OUT}/C_cross_anchor"
os.makedirs(out, exist_ok=True)
bins, status, tfs = load_status()
cells = tf_cells()
P = (status >= 3).astype(np.float32)
bi = BinIndex(bins)
mid = ((bins.start + bins.end) // 2).to_numpy()
chrom = bins.chrom.to_numpy()

sets = {"RBBP4_ourrun_1Mb": PATHS["rbbp4_ourrun_edges"],
        "RBBP4_wang_gold": PATHS["rbbp4_gold_edges"],
        "RBBP4_stage2_5Mb_combined": PATHS["rbbp4_stage2_5mb_edges"]}
for d in sorted(glob.glob(f"{PATHS['ourrun_dir']}/*/")):
    tf = os.path.basename(d.rstrip("/"))
    f = f"{d}/{tf}.peak_edges.tsv"
    if os.path.exists(f):
        sets[f"{tf}_ourrun_1Mb"] = f


def run(name, path):
    e = pd.read_csv(path, sep="\t", usecols=["peak1", "peak2"])
    a, b = parse_regions(e.peak1.values), parse_regions(e.peak2.values)
    ia = bi.lookup(a.chrom.values, a.start.values, a.end.values)
    ib = bi.lookup(b.chrom.values, b.start.values, b.end.values)
    ok = (ia >= 0) & (ib >= 0) & (ia != ib)
    info = dict(pairs=len(e), mapped=int(ok.sum()))
    ia, ib = ia[ok], ib[ok]
    key = np.unique(np.sort(np.c_[ia, ib], 1), axis=0)  # collapse pairs hitting the same bin pair
    ia, ib = key[:, 0], key[:, 1]
    info["unique_bin_pairs"] = len(ia)
    if len(ia) < MIN_PAIRS:
        return info, None
    Pa, Pb = P[ia], P[ib]
    Obs = (Pa.T @ Pb + Pb.T @ Pa).astype(np.float64)
    dist = np.abs(mid[ia] - mid[ib]).astype(float)
    edges = np.unique(np.r_[0, np.logspace(np.log10(max(dist.min(), 1)), np.log10(dist.max() + 1), 21)[1:]])
    dbin = np.clip(np.searchsorted(edges, dist, side="right") - 1, 0, len(edges) - 2)
    pool = np.unique(np.r_[ia, ib])
    pool_by = {}
    for c in np.unique(chrom[pool]):
        q = pool[chrom[pool] == c]
        o = np.argsort(mid[q])
        pool_by[c] = (mid[q][o], q[o])
    ends = (ia, ib)
    sum_n = np.zeros_like(Obs); ge = np.zeros_like(Obs); le = np.zeros_like(Obs)
    nofallback = []
    for _ in range(NDRAW):
        flip = rng.random(len(ia)) < 0.5
        x = np.where(flip, ib, ia)
        y = np.where(flip, ia, ib).copy()
        u = rng.random(len(ia))
        nf = 0
        for c, (pm, pi) in pool_by.items():
            sel = np.where(chrom[x] == c)[0]
            if len(sel) == 0:
                continue
            mx = mid[x[sel]]; lo = edges[dbin[sel]]; hi = edges[dbin[sel] + 1]
            r1a = np.searchsorted(pm, mx + lo, "left"); r1b = np.searchsorted(pm, mx + hi, "right")
            r2a = np.searchsorted(pm, mx - hi, "left"); r2b = np.searchsorted(pm, mx - lo, "right")
            n1 = np.maximum(r1b - r1a, 0); n2 = np.maximum(r2b - r2a, 0)
            if (lo == 0).any():  # avoid double-counting the anchor itself in the [0, hi] bin
                n2 = np.where(lo == 0, np.maximum(np.searchsorted(pm, mx, "left") - r2a, 0), n2)
            tot = n1 + n2
            has = tot > 0
            k = np.floor(u[sel] * np.maximum(tot, 1)).astype(np.int64)
            idx = np.where(k < n1, r1a + k, r2a + (k - n1))
            idx = np.clip(idx, 0, len(pi) - 1)
            cand = pi[idx]
            okc = has & (cand != x[sel])
            y[sel[okc]] = cand[okc]
            nf += int(okc.sum())
        nofallback.append(nf / len(ia))
        Px, Py = P[x], P[y]
        N = (Px.T @ Py + Py.T @ Px).astype(np.float64)
        sum_n += N; ge += N >= Obs; le += N <= Obs
    info["frac_pairs_redrawn"] = float(np.mean(nofallback))
    E = sum_n / NDRAW
    p_hi = (ge + 1) / (NDRAW + 1); p_lo = (le + 1) / (NDRAW + 1)
    p2 = np.minimum(1, 2 * np.minimum(p_hi, p_lo))
    iu = np.triu_indices(len(tfs))
    df = pd.DataFrame({"TF1": np.array(tfs)[iu[0]], "TF2": np.array(tfs)[iu[1]], "observed": Obs[iu],
                       "expected": E[iu], "log2_OE": np.log2((Obs[iu] + 1) / (E[iu] + 1)),
                       "p_enrich": p_hi[iu], "p_two_sided": p2[iu]})
    df["q_two_sided"] = bh(df.p_two_sided.values)
    df["q_enrich"] = bh(df.p_enrich.values)
    df = df.sort_values("log2_OE", ascending=False)
    df.to_csv(f"{out}/{name}_pairs.tsv", sep="\t", index=False, float_format="%.4g")
    L = np.log2((Obs + 1) / (E + 1))
    write_matrix(L, tfs, f"{out}/{name}_log2OE.tsv")
    return info, (df, L)


summary = {}
for name, path in sets.items():
    info, res = run(name, path)
    print(name, info, flush=True)
    if res is None:
        summary[name] = info
        continue
    df, L = res
    off = df[df.TF1 != df.TF2]
    sig = off[(off.q_enrich <= 0.05) & (off.observed >= 20)]
    info["n_offdiag_enriched_q05"] = int(len(sig))
    info["n_offdiag_depleted_q05"] = int(((off.q_two_sided <= 0.05) & (off.log2_OE < 0)).sum())
    info["top15"] = sig.head(15)[["TF1", "TF2", "observed", "expected", "log2_OE", "q_enrich"]].round(4).values.tolist()
    diag = df[df.TF1 == df.TF2]
    info["top_self"] = diag[diag.q_enrich <= 0.05].head(8)[["TF1", "observed", "expected", "log2_OE", "q_enrich"]].round(4).values.tolist()
    summary[name] = info
    if name.startswith("RBBP4"):
        lim = max(1.0, float(np.nanpercentile(np.abs(L), 99)))
        clustered_heatmap(L, tfs, f"{out}/{name}_log2OE.png", f"{name}: cross-anchor log2 O/E", vmin=-lim, vmax=lim,
                          cells=cells, use_corr=True)
with open(f"{out}/C_report.json", "w") as fh:
    json.dump(summary, fh, indent=1, default=float)
print(json.dumps({k: v for k, v in summary.items() if k.startswith("RBBP4")}, indent=1, default=float))
print("done")
