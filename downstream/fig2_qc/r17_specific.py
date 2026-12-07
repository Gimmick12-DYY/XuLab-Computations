#!/usr/bin/env python
"""Round 17 (round13/SPEC17.md): TF-specific ChIP sites without DESeq2 (A strict uniqueness, B z-score margin),
motif-centred, + random ATAC control block; ratio tracks vs 78-TF pool and depth-matched other-5 (bg5); 6x6 stats."""
from itertools import permutations

import numpy as np
import pandas as pd
import pyBigWig
from scipy.ndimage import gaussian_filter1d

from r14_variants import BW, CTR, FL, INP, LAB, O13, Rg, SD, TFS, hist, motif_centre, sh, tss
from r13_common import PEAKS, chip_prof, imp_prof
from fig2_common import DM_DEPTH

pd.set_option("display.width", 250)
O11 = O13.parent / "round11_chipdeseq2"; ATAC = "/vast/som/xujie_lab/Ref/HEK293T/ATAC/HEK293T_ATAC_union3.bed.gz"
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz")); OTH = [t for t in TF79 if t not in TFS]
P6, P5 = np.array(list(permutations(range(6)))), np.array(list(permutations(range(5))))
rng = np.random.default_rng(17)


def bed(df, name):
    f = O13 / name; df.to_csv(f, sep="\t", header=False, index=False); return f


def occupancy(c, a, b):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: np.arange(len(c))}), "r17_occ.bed"); occ = np.zeros(len(c), int)
    for t in TF79:
        L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 8]); pk = bed(L[L[8] >= 1.30103][[0, 1, 2]], "r17_pk.bed")
        occ += np.array([int(l.split("\t")[-1]) > 0 for l in sh(f"bedtools intersect -c -a {f} -b {pk}").splitlines()])
    return occ


def near(c, a, b, other, w):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: np.arange(len(c))}), "r17_near.bed"); out = np.zeros(len(c), bool)
    out[[int(l.split("\t")[3]) for l in sh(f"bedtools window -u -w {w} -a {f} -b {other}").splitlines()]] = True
    return out


def load_peaks(t):
    P = pd.read_csv(PEAKS[t], sep="\t", header=None); P = P[P[0].isin(CH)]
    sm = P[1] + P[9] if P.shape[1] >= 10 else (P[1] + P[2]) // 2
    return pd.DataFrame({"chrom": P[0].values, "start": P[1].values, "end": P[2].values, "summit": sm.values.astype(np.int64),
                         "sig": P[6].values.astype(float)})


PK = {t: load_peaks(t) for t in TFS}
for t in TFS:
    bed(PK[t][["chrom", "start", "end"]], f"r17_{t}_peaks.bed")
allpk = bed(pd.concat([PK[t][["chrom", "start", "end"]] for t in TFS]).sort_values(["chrom", "start"]), "r17_all6.bed")
rep = []
# ---------- A ----------
A = {}
for t in TFS:
    P = PK[t].sort_values("sig", ascending=False).drop_duplicates(["chrom", "summit"]).reset_index(drop=True)
    oth = bed(pd.concat([PK[u][["chrom", "start", "end"]] for u in TFS if u != t]), "r17_oth.bed")
    uniq = ~near(P.chrom.values, P.start.values, P.end.values, oth, 250)
    dist = ~near(P.chrom.values, P.summit.values, P.summit.values + 1, tss, 2000)
    k = np.flatnonzero(uniq & dist); hot = occupancy(P.chrom.values[k], P.summit.values[k] - 250, P.summit.values[k] + 250) >= 40
    k = k[~hot][:1500]; A[t] = (P.chrom.values[k], P.summit.values[k])
    rep.append(dict(definition="A", TF=t, peaks=len(P), unique=int(uniq.sum()), unique_distal=int((uniq & dist).sum()),
                    unique_distal_nonHOT=int((~hot).sum()), used=len(k)))
# ---------- B ----------
cnt = pd.read_csv(O11 / "counts.tsv.gz", sep="\t"); X = np.log2(np.stack([cnt.values[:, 2 * j] + cnt.values[:, 2 * j + 1] for j in range(6)], 1) + 1)
mid = ((Rg.start + Rg.end) // 2).values
dist = ~near(Rg.chrom.values, Rg.start.values, Rg.end.values, tss, 2000)
kk = np.flatnonzero(dist); hot = occupancy(Rg.chrom.values[kk], Rg.start.values[kk], Rg.end.values[kk]) >= 40; kk = kk[~hot]
Z = (X[kk] - X[kk].mean(0)) / X[kk].std(0)
B = {}
for j, t in enumerate(TFS):
    mg = Z[:, j] - np.delete(Z, j, 1).max(1); ok = (Z[:, j] > 1.5) & (mg > 1)
    sel = np.flatnonzero(ok)[np.argsort(-mg[ok], kind="stable")][:1500]; r = kk[sel]
    s = Rg[f"summit_{t}"].values[r].astype(np.int64); s = np.where(s >= 0, s, mid[r])
    B[t] = (Rg.chrom.values[r], s)
    rep.append(dict(definition="B", TF=t, union_distal_nonHOT=len(kk), z_gt_1_5=int((Z[:, j] > 1.5).sum()), assigned=int(ok.sum()), used=len(sel)))
# ---------- control ----------
At = pd.read_csv(ATAC, sep="\t", header=None, usecols=[0, 1, 2]); At = At[At[0].isin(CH)].reset_index(drop=True)
m = ((At[1] + At[2]) // 2).values.astype(np.int64)
ok = ~near(At[0].values, At[1].values, At[2].values, allpk, 0) & ~near(At[0].values, m, m + 1, tss, 2000)
cand = rng.permutation(np.flatnonzero(ok))[:3000]; hot = occupancy(At[0].values[cand], m[cand] - 250, m[cand] + 250) >= 40
cand = cand[~hot][:1000]; CTRL = (At[0].values[cand], m[cand])
rep.append(dict(definition="control", TF="ATAC", used=len(cand)))
R = pd.DataFrame(rep); R.to_csv(O13 / "r17_n.tsv", sep="\t", index=False); print(R.to_string(), flush=True)

# ---------- counts for all 79 TFs, thinning ----------
def counts_all(c, s):
    C, T = {}, {}
    for t in TF79:
        z = np.load(INP / "five" / f"{t}.npz"); C[t] = hist(z, c, s); T[t] = sum(len(z[k]) for k in z.files)
    return C, T


def lr(N, Bg, m):
    return np.log2(max(N[m][:, CTR].sum() + .5, .5) / max(N[m][:, FL].sum() + .5, .5)) - np.log2(max(Bg[m][:, CTR].sum() + .5, .5) / max(Bg[m][:, FL].sum() + .5, .5))


def st(M):
    n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)


def perm_p(M):
    o = st(M); p6 = np.mean([st(M[:, p]) >= o - 1e-12 for p in P6]); o5 = st(M[1:, 1:]); p5 = np.mean([st(M[1:, 1:][:, p]) >= o5 - 1e-12 for p in P5])
    return o, p6, o5, p5


def stats(V, bgname, Num, Bg, blk, bulk):
    SC = np.array([[lr(Num[i], Bg[i], blk == b) for b in range(6)] for i in range(6)])
    gb, go = [], []
    for b in range(6):
        for g in np.array_split(np.flatnonzero(blk == b), 30):
            if len(g):
                gb.append(np.log2(bulk[g].mean(0) + .01)); go.append([lr(Num[i][g], Bg[i][g], slice(None)) for i in range(6)])
    gb, go = np.array(gb), np.array(go)
    SG = np.array([[np.corrcoef(gb[:, i], go[:, j])[0, 1] for j in range(6)] for i in range(6)])
    out = []
    for nm, M in (("score", SC), ("summitgroup_r", SG)):
        o, p6, o5, p5 = perm_p(M); rk = {t: int(1 + (M[i] > M[i, i]).sum()) for i, t in enumerate(TFS)}
        pd.DataFrame(M, TFS, TFS).to_csv(O13 / f"r17{V}_{bgname}_{nm}.tsv", sep="\t", float_format="%.3f")
        out.append(f"[{V} {bgname}] {nm} (rows = {'our TF' if nm == 'score' else 'ChIP'}, cols = {'block' if nm == 'score' else 'our TF'})\n"
                   f"{pd.DataFrame(M, TFS, TFS).round(3).to_string()}\nown rank {rk}; diag-off {o:.3f} p={p6:.4f} | no CTCF {o5:.3f} p={p5:.3f}")
    txt = "\n".join(out); print(txt, flush=True); return SC, SG, txt


def ratio(Num, Bg):
    g = lambda A: gaussian_filter1d(A.astype(float), 3, axis=-1)
    return np.log2((g(Num) + 1) / (g(Bg) + 1))


def agg(Xr, blk, ng=50):
    rows, nb = [], []
    for b in range(6 + 1):
        ix = np.flatnonzero(blk == b)
        parts = [p for p in np.array_split(ix, min(ng, len(ix))) if len(p)] if len(ix) else []
        rows += [np.nanmean(Xr[:, p], 1) for p in parts]; nb.append(len(parts))
    return np.stack(rows, 1), np.array(nb)


for V, D_ in (("A", A), ("B", B)):
    cs, ss, bl = [], [], []
    for b, t in enumerate(TFS):
        c, s = D_[t]
        if len(c):
            i, cen = motif_centre(t, c, s); s = s.copy(); s[i] = cen
            print(f"{V} {t}: motif-centred {len(i)} of {len(s)}", flush=True)
            bw = pyBigWig.open(str(BW / f"{t}.bw")); own = np.array([np.nan_to_num(bw.stats(ci, int(x - 250), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
            o = np.argsort(-own, kind="stable"); cs.append(c[o]); ss.append(s[o]); bl.append(np.full(len(c), b))
    cs.append(CTRL[0]); ss.append(CTRL[1]); bl.append(np.full(len(CTRL[0]), 6))
    c, s, blk = np.concatenate(cs), np.concatenate(ss).astype(np.int64), np.concatenate(bl).astype(int)
    C, T = counts_all(c, s); tot = sum(C.values()); tt = sum(T.values())
    Num = np.stack([C[t] for t in TFS]); Pool = np.stack([(tot - C[t]) * T[t] / (tt - T[t]) for t in TFS])
    bws = [pyBigWig.open(str(BW / f"{t}.bw")) for t in TFS]
    bulk = np.stack([[np.nan_to_num(w.stats(ci, int(x - 100), int(x + 100), type="mean")[0] or 0) for ci, x in zip(c, s)] for w in bws], 1)
    m6 = blk < 6
    stats(V, "pool78", Num[:, m6], Pool[:, m6], blk[m6], bulk[m6])
    # bg5: thin all 79 to ZNF777 depth, 3 seeds
    thin = {}
    for sd in (11, 22, 33):
        r_ = np.random.default_rng(sd); thin[sd] = {t: r_.binomial(C[t].astype(np.int64), min(1.0, DM_DEPTH / T[t])).astype(np.float32) for t in TF79}
    N5 = np.mean([np.stack([thin[sd][t] for t in TFS]) for sd in thin], 0)
    B5 = np.mean([np.stack([np.mean([thin[sd][u] for u in TFS if u != t], 0) for t in TFS]) for sd in thin], 0)
    SC5, SG5, _ = stats(V, "bg5", N5[:, m6], B5[:, m6], blk[m6], bulk[m6])
    nul_sc, nul_sg = [], []
    for k in range(200):
        Bn = np.stack([np.mean([thin[11][u] for u in rng.choice(OTH, 5, replace=False)], 0) for _ in TFS])
        SCn = np.array([[lr(thin[11][TFS[i]][m6], Bn[i][m6], blk[m6] == b) for b in range(6)] for i in range(6)])
        nul_sc.append(st(SCn))
    nul_sc = np.array(nul_sc)
    B11 = np.stack([np.mean([thin[11][u] for u in TFS if u != t], 0) for t in TFS])
    obs = st(np.array([[lr(thin[11][TFS[i]][m6], B11[i][m6], blk[m6] == b) for b in range(6)] for i in range(6)]))
    txt = (f"[{V} bg5 random-background null, seed 11] observed diag-off (score, other-5 bg) {obs:.3f}; null of 200 random 5-TF backgrounds "
           f"mean {nul_sc.mean():.3f} sd {nul_sc.std():.3f}; p = {np.mean(nul_sc >= obs):.3f}")
    print(txt, flush=True); (O13 / f"r17{V}_bg5_randomnull.txt").write_text(txt)
    rp, r5 = ratio(Num, Pool), ratio(N5, B5)
    ap, nb = agg(rp, blk); a5, _ = agg(r5, blk)
    chip = chip_prof(c, s, 2000, 50)
    ac, _ = agg(chip, blk)
    imp = imp_prof(c, s, 10)
    names = np.array([f"{t} ChIP-specific ({V})" for t in TFS] + ["random ATAC control"])
    np.savez_compressed(SD / f"tornado17_{V}.npz", tfs=np.array(TFS), chrom=c, summit=s, block=blk, block_n=np.bincount(blk, minlength=7), block_names=names,
                        chip=chip, ratio_pool=rp.astype(np.float32), imp=imp, agg_n=nb, agg_chip=ac, agg_pool=ap, agg_bg5=a5)
print("done")
