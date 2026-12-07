#!/usr/bin/env python
"""Round 13b (SPEC.md): differential sites from our data (raw and imputed; one TF vs the other 5), then bulk ChIP and our
tracks at those sites. Writes source_data/tornado13_ourdiff_{raw,imputed}.npz and OUT/round13/b_*.tsv."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import binom
from statsmodels.stats.multitest import multipletests

from r13_common import (BLACKLIST, CH, INP, LAB, O13, SD, TFS, chip_prof, imp_prof, imp_setup, near_chip, peak_flank,
                        ranks, raw_prof, sh, table)
from fig2_common import DM_DEPTH

pd.set_option("display.width", 250)
# ---------- raw ----------
parts = []
for t in TFS:
    L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=range(10)); L = L[L[0].isin(CH) & (L[8] >= 1.30103)]
    sm = L[1] + L[9]; parts.append(pd.DataFrame({0: L[0].values, 1: (sm - 250).clip(lower=0).values, 2: (sm + 250).values,
                                                 "tf": t, "summit": sm.values, "q": L[8].values}))
A = pd.concat(parts).sort_values([0, 1]).reset_index(drop=True)
A[[0, 1, 2]].to_csv(O13 / "b_summits.bed", sep="\t", header=False, index=False)
m = sh(f"bedtools merge -i {O13 / 'b_summits.bed'} | bedtools intersect -v -a - -b {BLACKLIST}")
S = pd.read_csv(pd.io.common.StringIO(m), sep="\t", header=None, names=["chrom", "start", "end"])
cen = np.zeros((len(S), 6), np.int64) - 1
for ch, g in S.groupby("chrom"):
    a = A[A[0] == ch]; k = np.searchsorted(g.start.values, a[1].values, side="right") - 1
    ok = (k >= 0) & (a[2].values <= g.end.values[np.clip(k, 0, None)])
    a = a[ok].assign(row=g.index.values[k[ok]]).sort_values("q", ascending=False).drop_duplicates(["row", "tf"])
    for j, t in enumerate(TFS):
        b = a[a.tf == t]; cen[b.row.values, j] = b.summit.values
mid = ((S.start + S.end) // 2).values
X = np.zeros((len(S), 6), np.int64)
for j, t in enumerate(TFS):
    z = np.load(INP / "five" / f"{t}.npz"); tot = sum(len(z[k]) for k in z.files)
    for ch, g in S.groupby("chrom"):
        if ch in z.files:
            q = z[ch]; X[g.index.values, j] = np.searchsorted(q, g.end.values) - np.searchsorted(q, g.start.values)
    X[:, j] = np.random.default_rng(11).binomial(X[:, j], min(1.0, DM_DEPTH / tot))
res = []; sel = {}
for j, t in enumerate(TFS):
    x = X[:, j]; y = X.sum(1) - x; nn = x + y
    p = np.where(nn > 0, binom.sf(x - 1, nn, 1 / 6), 1.0); q = multipletests(p, method="fdr_bh")[1]
    fc = (x + 0.5) / ((y + 0.5) / 5); d = np.flatnonzero((q < 0.05) & (fc > 2))
    res.append(dict(TF=t, sites=len(S), n_differential=len(d), n_q05=int((q < .05).sum())))
    d = d[np.lexsort((-x[d], q[d]))][:1000]; d = d[np.argsort(-x[d], kind="stable")]
    sel[t] = d
Nr = pd.DataFrame(res); Nr.to_csv(O13 / "b_n_raw.tsv", sep="\t", index=False); print("raw\n", Nr.to_string(), flush=True)
blk = np.concatenate([[j] * len(sel[t]) for j, t in enumerate(TFS)]).astype(int); ix = np.concatenate([sel[t] for t in TFS])
c = S.chrom.values[ix]; s = np.array([cen[r, j] if cen[r, j] >= 0 else mid[r] for r, j in zip(ix, blk)], np.int64)
chip = chip_prof(c, s, 2000, 50); raw = raw_prof(c, s, 2000, 50)
NB = 80; ctr, fl = slice(38, 42), np.r_[0:10, 70:80]
Mc = peak_flank(chip, blk, ctr, fl); Mr = peak_flank(raw, blk, ctr, fl)
nr = near_chip(c, s - 1, s + 1); Fr = np.array([[nr[blk == b, j].mean() if (blk == b).any() else np.nan for j in range(6)] for b in range(6)])
for nm, M, rl, cl in (("raw_chip_peakflank", Mc, [f"{t} ChIP" for t in TFS], [f"{t} block" for t in TFS]),
                      ("raw_ours_peakflank", Mr, [f"{t} (ours)" for t in TFS], [f"{t} block" for t in TFS]),
                      ("raw_near_chip", Fr, [f"{t} block" for t in TFS], [f"near {t} ChIP" for t in TFS])):
    T = table(M, rl, cl); T.to_csv(O13 / f"b_{nm}.tsv", sep="\t", float_format="%.3f"); print(nm, "\n", T.round(3).to_string(), flush=True)
print("raw ChIP own-block rank", ranks(Mc), flush=True)
np.savez_compressed(SD / "tornado13_ourdiff_raw.npz", tfs=np.array(TFS), block=blk, block_names=np.array([f"our {t} diff." for t in TFS]),
                    block_n=np.bincount(blk, minlength=6), chip=chip, raw=raw, chipW=2000, rawW=2000)
# ---------- imputed ----------
I = imp_setup(); fm = np.flatnonzero(I["fmask"]); off = I["off"]
k6 = [I["tf79"].index(t) for t in TFS]; nc = np.array([I["ncell"][k] for k in k6], float)
inv = {}
for ch, (o, n_) in off.items():
    inv[ch] = (o, n_)
chrom_of = np.empty(I["N"], object)
for ch, (o, n_) in off.items():
    chrom_of[o:o + n_] = ch
resi = []
for arm, fn in (("all", "imp79_mdrop5.npz"), ("added", "imp79_mdrop5_added.npz")):
    M = sp.load_npz(INP / fn).tocsr()
    F = np.column_stack([M[k].toarray().ravel()[fm] / I["ncell"][k] for k in k6])     # fraction of cells, masked bins
    C = np.rint(F * nc).astype(np.int64)
    seli = {}
    for j, t in enumerate(TFS):
        x = C[:, j]; y = C.sum(1) - x; nn = x + y; p0 = nc[j] / nc.sum()
        p = np.where(nn > 0, binom.sf(x - 1, nn, p0), 1.0); q = multipletests(p, method="fdr_bh")[1]
        fc = (F[:, j] + 1e-6) / (np.delete(F, j, 1).mean(1) + 1e-6); d = np.flatnonzero((q < 0.05) & (fc > 2))
        resi.append(dict(arm=arm, TF=t, bins=len(fm), n_differential=len(d), n_q05=int((q < .05).sum())))
        d = d[np.lexsort((-F[d, j], q[d]))][:1000]; seli[t] = d[np.argsort(-F[d, j], kind="stable")]
    if arm == "all":
        SEL = seli
Ni = pd.DataFrame(resi); Ni.to_csv(O13 / "b_n_imputed.tsv", sep="\t", index=False); print("imputed\n", Ni.to_string(), flush=True)
blk = np.concatenate([[j] * len(SEL[t]) for j, t in enumerate(TFS)]).astype(int); gb = fm[np.concatenate([SEL[t] for t in TFS])] if len(blk) else np.array([], int)
c = chrom_of[gb]; s = np.array([(g - off[ch][0]) * 1000 + 500 for g, ch in zip(gb, c)], np.int64)
chip = chip_prof(c, s, 5000, 100); imp = imp_prof(c, s, 10)
Mc = peak_flank(chip, blk, slice(48, 52), np.r_[0:10, 90:100])
nr = near_chip(c, s - 500, s + 500); Fr = np.array([[nr[blk == b, j].mean() if (blk == b).any() else np.nan for j in range(6)] for b in range(6)])
for nm, M, rl, cl in (("imp_chip_peakflank", Mc, [f"{t} ChIP" for t in TFS], [f"{t} block" for t in TFS]),
                      ("imp_near_chip", Fr, [f"{t} block" for t in TFS], [f"near {t} ChIP" for t in TFS])):
    T = table(M, rl, cl); T.to_csv(O13 / f"b_{nm}.tsv", sep="\t", float_format="%.3f"); print(nm, "\n", T.round(3).to_string(), flush=True)
print("imputed ChIP own-block rank", ranks(Mc), flush=True)
np.savez_compressed(SD / "tornado13_ourdiff_imputed.npz", tfs=np.array(TFS), block=blk, block_names=np.array([f"our {t} diff. (imputed)" for t in TFS]),
                    block_n=np.bincount(blk, minlength=6), chip=chip, imp=imp, chipW=5000, impK=10)
print("done")
