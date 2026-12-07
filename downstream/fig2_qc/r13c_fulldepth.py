#!/usr/bin/env python
"""Round 13c (round13/SPEC13c.md): 13b raw reverse direction at full depth; variants summit +-250 bp and +-1 kb.
Writes source_data/tornado13_ourdiff_raw_fulldepth{,_2kb}.npz and OUT/round13/c_*.tsv."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

from r13_common import BLACKLIST, CH, INP, LAB, O13, SD, TFS, chip_prof, near_chip, peak_flank, raw_prof, sh, table

pd.set_option("display.width", 250)
parts = []
for t in TFS:
    L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=range(10)); L = L[L[0].isin(CH) & (L[8] >= 1.30103)]
    parts.append(pd.DataFrame({"chrom": L[0].values, "tf": t, "summit": (L[1] + L[9]).values, "q": L[8].values}))
A = pd.concat(parts).sort_values(["chrom", "summit"]).reset_index(drop=True)
five = {t: np.load(INP / "five" / f"{t}.npz") for t in TFS}
dep = np.array([sum(len(five[t][k]) for k in five[t].files) for t in TFS], float)
print("full depth", dict(zip(TFS, dep.astype(int))), flush=True)
for hw, tag in ((250, ""), (1000, "_2kb")):
    bed = O13 / f"c_summits{tag}.bed"
    pd.DataFrame({0: A.chrom, 1: (A.summit - hw).clip(lower=0), 2: A.summit + hw}).sort_values([0, 1]).to_csv(bed, sep="\t", header=False, index=False)
    m = sh(f"bedtools merge -i {bed} | bedtools intersect -v -a - -b {BLACKLIST}")
    S = pd.read_csv(pd.io.common.StringIO(m), sep="\t", header=None, names=["chrom", "start", "end"])
    cen = np.zeros((len(S), 6), np.int64) - 1
    for ch, g in S.groupby("chrom"):
        a = A[A.chrom == ch]; k = np.searchsorted(g.start.values, a.summit.values - hw, side="right") - 1
        ok = (k >= 0) & (a.summit.values + hw <= g.end.values[np.clip(k, 0, None)])
        a = a[ok].assign(row=g.index.values[k[ok]]).sort_values("q", ascending=False).drop_duplicates(["row", "tf"])
        for j, t in enumerate(TFS):
            b = a[a.tf == t]; cen[b.row.values, j] = b.summit.values
    mid = ((S.start + S.end) // 2).values
    X = np.zeros((len(S), 6), np.int64)
    for j, t in enumerate(TFS):
        for ch, g in S.groupby("chrom"):
            if ch in five[t].files:
                q = five[t][ch]; X[g.index.values, j] = np.searchsorted(q, g.end.values) - np.searchsorted(q, g.start.values)
    res = []; sel = {}
    for j, t in enumerate(TFS):
        x = X[:, j]; y = X.sum(1) - x; nn = x + y; p0 = dep[j] / dep.sum(); do = dep.sum() - dep[j]
        p = np.where(nn > 0, binom.sf(x - 1, nn, p0), 1.0); q = multipletests(p, method="fdr_bh")[1]
        fc = ((x + .5) / dep[j]) / ((y + .5) / do); d = np.flatnonzero((q < 0.05) & (fc > 2))
        res.append(dict(variant=f"+-{hw}", TF=t, sites=len(S), median_reads_TF=float(np.median(x)), n_differential=len(d), n_q05=int((q < .05).sum())))
        d = d[np.lexsort((-x[d], q[d]))][:1000]; sel[t] = d[np.argsort(-x[d], kind="stable")]
    N = pd.DataFrame(res); N.to_csv(O13 / f"c_n{tag}.tsv", sep="\t", index=False); print(N.to_string(), flush=True)
    blk = np.concatenate([[j] * len(sel[t]) for j, t in enumerate(TFS)]).astype(int); ix = np.concatenate([sel[t] for t in TFS]).astype(int)
    c = S.chrom.values[ix]; s = np.array([cen[r, j] if cen[r, j] >= 0 else mid[r] for r, j in zip(ix, blk)], np.int64)
    chip = chip_prof(c, s, 2000, 50); raw = raw_prof(c, s, 2000, 50)
    ctr, fl = slice(38, 42), np.r_[0:10, 70:80]
    Mc = peak_flank(chip, blk, ctr, fl); Mr = peak_flank(raw, blk, ctr, fl)
    nb = np.bincount(blk, minlength=6); few = nb < 20
    Mc[:, few] = np.nan; Mr[:, few] = np.nan
    nr = near_chip(c, s - 1, s + 1); Fr = np.array([[nr[blk == b, j].mean() if nb[b] else np.nan for j in range(6)] for b in range(6)])
    for nm, M, rl, cl in (("chip_peakflank", Mc, [f"{t} ChIP" for t in TFS], [f"{t} block" for t in TFS]),
                          ("ours_peakflank", Mr, [f"{t} (ours)" for t in TFS], [f"{t} block" for t in TFS]),
                          ("near_chip", Fr, [f"{t} block" for t in TFS], [f"near {t} ChIP" for t in TFS])):
        T = table(M, rl, cl); T.to_csv(O13 / f"c_{nm}{tag}.tsv", sep="\t", float_format="%.3f"); print(nm, tag, "\n", T.round(3).to_string(), flush=True)
    rk = {t: ("too few" if few[i] else int(1 + (np.nan_to_num(Mc[i], nan=-1) > Mc[i, i]).sum())) for i, t in enumerate(TFS)}
    rkc = {t: ("too few" if few[i] else int(1 + (np.nan_to_num(Mc[:, i], nan=-1) > Mc[i, i]).sum())) for i, t in enumerate(TFS)}
    print("ChIP own-block rank, within ChIP row", rk, "| within block column", rkc, flush=True)
    np.savez_compressed(SD / f"tornado13_ourdiff_raw_fulldepth{tag}.npz", tfs=np.array(TFS), block=blk,
                        block_names=np.array([f"our {t} diff." for t in TFS]), block_n=nb, chip=chip, raw=raw, chipW=2000, rawW=2000)
print("done")
