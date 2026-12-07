#!/usr/bin/env python
"""Round 16 (round13/SPEC16.md): diagnose round 11 ChIP-differential peaks, build truly specific sets (no other ChIP
called, not HOT, LFC >= 2), ChIP-only and our-data tornados + 14A evaluation. Writes source_data/tornado16_*.npz."""
import numpy as np
import pandas as pd

from r14_variants import D, LAB, O13, Rg, SD, TFS, all_counts, cpg_like, evaluate, sh, sort_own, tss
from r13_common import chip_prof, imp_prof

pd.set_option("display.width", 250)
O11 = O13.parent / "round11_chipdeseq2"
called = np.stack([Rg[f"summit_{t}"].values >= 0 for t in TFS], 1)
cnt = pd.read_csv(O11 / "counts.tsv.gz", sep="\t")
lg = np.log(cnt.values.astype(float)); ok = np.isfinite(lg).all(1)
sf = np.exp(np.median(lg[ok] - lg[ok].mean(1, keepdims=True), axis=0)); nrm = cnt.values / sf
chipn = np.stack([nrm[:, 2 * j:2 * j + 2].mean(1) for j in range(6)], 1)
med = np.array([np.median(chipn[called[:, j], j]) for j in range(6)]); above = chipn >= med
print("size factors", dict(zip(cnt.columns, sf.round(3))), "\nmedian at own peaks", dict(zip(TFS, med.round(1))), flush=True)
reg = O13 / "r16_regions.bed"
Rg[["chrom", "start", "end"]].assign(i=np.arange(len(Rg))).to_csv(reg, sep="\t", header=False, index=False)
tf79 = sorted(p.split("TF.")[-1] for p in sh("ls -d /vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/TF.*").split())
occ = np.zeros(len(Rg), int)
for t in tf79:
    pk = O13 / "r16_pk.bed"
    L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 8]); L[L[8] >= 1.30103][[0, 1, 2]].to_csv(pk, sep="\t", header=False, index=False)
    occ += np.array([int(l.split("\t")[-1]) > 0 for l in sh(f"bedtools intersect -c -a {reg} -b {pk}").splitlines()])
HOT = occ >= 40
print(f"79-TF occupancy: {len(tf79)} TFs; HOT (>=40) regions {HOT.sum()} of {len(Rg)}", flush=True)
summ = {t: Rg[f"summit_{t}"].values.astype(np.int64) for t in TFS}


def flags(j, idx):
    t = TFS[j]; c, s = Rg.chrom.values[idx], summ[t][idx]
    tmp = O13 / "r16_tmp.bed"; pd.DataFrame({0: c, 1: s, 2: s + 1, 3: np.arange(len(s))}).to_csv(tmp, sep="\t", header=False, index=False)
    pr = np.zeros(len(s), bool); pr[[int(l.split("\t")[3]) for l in sh(f"bedtools window -u -w 1000 -a {tmp} -b {tss}").splitlines()]] = True
    return pr, cpg_like(c, s)


def diagnose(name, sets):
    rows = []
    for j, t in enumerate(TFS):
        idx = sets[t]
        if not len(idx):
            rows.append(dict(set=name, ChIP=t, n=0)); continue
        oth = [k for k in range(6) if k != j]; kc = called[idx][:, oth].sum(1); ks = above[idx][:, oth].sum(1)
        pr, cg = flags(j, idx); l = D[t].lfc.values[idx]
        r = dict(set=name, ChIP=t, n=len(idx), lfc_q10=np.quantile(l, .1), lfc_med=np.median(l), lfc_q90=np.quantile(l, .9),
                 promoter=pr.mean(), cpg_like=cg.mean(), hot79=HOT[idx].mean(), occ79_median=float(np.median(occ[idx])))
        for k in range(6):
            r[f"called_by_{k}_others"] = float(np.mean(kc == k))
        for k in range(6):
            r[f"signal_in_{k}_others"] = float(np.mean(ks == k))
        rows.append(r)
    T = pd.DataFrame(rows); T.to_csv(O13 / f"r16_diag_{name}.tsv", sep="\t", index=False, float_format="%.3f")
    print(f"--- {name}\n", T.round(3).to_string(), flush=True); return T


def base(t):
    return (np.nan_to_num(D[t].padj.values, nan=1) < 0.05) & (Rg[f"summit_{t}"].values >= 0)


old = {t: np.flatnonzero(base(t) & (D[t].lfc.values > 1)) for t in TFS}
diagnose("old_padj05_lfc1", old)
spec_wp, spec = {}, {}
for j, t in enumerate(TFS):
    oth = [k for k in range(6) if k != j]
    d = np.flatnonzero(base(t) & (D[t].lfc.values >= 2) & (called[:, oth].sum(1) == 0) & ~HOT)
    d = d[np.argsort(-D[t].lfc.values[d], kind="stable")]
    print(f"{t}: specific candidates {len(d)}", flush=True)
    spec_wp[t] = d[:1000]
    pr, cg = flags(j, d); spec[t] = d[~pr & ~cg][:1000]
diagnose("specific_withpromoters", spec_wp); diagnose("specific", spec)


def rows_of(sets):
    out = []
    for b, t in enumerate(TFS):
        idx = sets[t]; c, s = Rg.chrom.values[idx], summ[t][idx]
        if len(idx):
            o = sort_own(t, c, s); out.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
    R = pd.concat(out, ignore_index=True); return R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)


oldtop = {t: old[t][np.argsort(-D[t].lfc.values[old[t]], kind="stable")][:1000] for t in TFS}
co, so, bo = rows_of(oldtop); cn, sn, bn = rows_of(spec)
np.savez_compressed(SD / "tornado16_chiponly.npz", tfs=np.array(TFS), chip_old=chip_prof(co, so, 2000, 50), block_old=bo,
                    n_old=np.bincount(bo, minlength=6), chip_new=chip_prof(cn, sn, 2000, 50), block_new=bn, n_new=np.bincount(bn, minlength=6))
for V, sets in (("specific", spec), ("specific_withpromoters", spec_wp)):
    c, s, blk = rows_of(sets)
    C, T = all_counts(c, s); sc_ = sum(C.values()); st_ = sum(T.values())
    raw = np.stack([C[t] * 1e6 / T[t] for t in TFS]); pool = np.stack([(sc_ - C[t]) * 1e6 / (st_ - T[t]) for t in TFS])
    evaluate(f"16_{V}", c, s, blk, raw, np.stack([C[t] for t in TFS]), pool, np.stack([sc_ - C[t] for t in TFS]), TFS)
    extra = {}
    if V == "specific":
        I = imp_prof(c, s, 10); extra["imp"] = I
        Mi = np.array([[np.nanmean(np.nanmean(I[i, blk == b], 0)[[10]]) / max(np.nanmean(np.nanmean(I[i, blk == b], 0)[np.r_[0:3, 18:21]]), 1e-9) for b in range(6)] for i in range(6)])
        print("imputed peak/flank\n", pd.DataFrame(Mi, TFS, TFS).round(2).to_string(), "\nown rank", {t: int(1 + (Mi[i] > Mi[i, i]).sum()) for i, t in enumerate(TFS)}, flush=True)
    np.savez_compressed(SD / f"tornado16_{V}.npz", tfs=np.array(TFS), block=blk, block_n=np.bincount(blk, minlength=6),
                        block_names=np.array([f"{t} specific" for t in TFS]), chip=chip_prof(c, s, 2000, 50),
                        ours=(raw - pool).astype(np.float32), raw=raw.astype(np.float32), **extra)
print("done")
