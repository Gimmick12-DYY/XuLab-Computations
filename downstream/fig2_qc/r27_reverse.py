#!/usr/bin/env python
"""Round 27 (round13/SPEC27.md): reverse direction, loose and non-exclusive sites from our raw or imputed data, judged on bulk ChIP."""
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

import r24e_tornado as E
from fig2_common import BLACKLIST
from r13_common import LAB, PEAKS, imp_setup
from r14_variants import FL, INP, TFS

ARM, LV = sys.argv[1], sys.argv[2]; assert ARM in ("raw", "imputed") and LV in ("L1", "L2", "L3")
SHARED = "shared" in sys.argv[3:]   # user 2026-12-21: every region must be a site of >= 2 of the 6 TFs
NAME = (f"shared_{ARM}" + {"L3": "", "L2": "_fc12", "L1": "_fc15"}[LV]) if SHARED else f"reverse_{ARM}_{LV}"; CUT = {"L1": np.log2(1.5), "L2": np.log2(1.2), "L3": -np.inf}[LV]
E.PREFIX = "fig2_tornado_r28_" if SHARED else "fig2_tornado_r27_"; E.O24 = E.O24.parent / "r27"; E.O24.mkdir(exist_ok=True); O = E.O24; rg = np.random.default_rng(2727)
SH = lambda cmd: E.sh("set -o pipefail; " + cmd)   # own bedtools calls: a missing tool must fail, not return nothing
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]


def black(c, a, b):
    f = E.bed(pd.DataFrame({0: c, 1: a, 2: b, 3: np.arange(len(c))}), f"r27_bl_{NAME}.bed")
    x = SH(f"bedtools intersect -u -a {f} -b {BLACKLIST} | cut -f4").split(); m = np.ones(len(c), bool); m[np.array(x, int)] = False; return m


def peak_hit(c, a, b):
    f = E.bed(pd.DataFrame({0: c, 1: a, 2: b, 3: np.arange(len(c))}), f"r27_pk_{NAME}.bed"); H = np.zeros((6, len(c)), bool)
    for i, t in enumerate(TFS):
        x = SH(f"bedtools intersect -u -a {f} -b {PEAKS[t]} | cut -f4").split(); H[i, np.array(x, int)] = True
    return H


def shared(R6, W):
    blk = R6.block.values; hit = np.zeros((6, len(R6)), bool)
    for j in range(6):
        o = R6[blk == j]
        for ch, g in R6.groupby("chrom"):
            q = np.sort(o.summit[o.chrom == ch].values)
            if len(q):
                i = np.searchsorted(q, g.summit.values); d = np.minimum(np.abs(g.summit.values - q[np.clip(i, 0, len(q) - 1)]), np.abs(g.summit.values - q[np.clip(i - 1, 0, len(q) - 1)]))
                hit[j, g.index.values] = d <= W
    return hit


blocks, CAND = [], []
if ARM == "raw":
    TT = sum(E.TOT.values()); RAWC = []
    def cpm_window(c, s, W=250):
        C = {t: np.zeros(len(s)) for t in E.TF79}
        for t in E.TF79:
            for ch in np.unique(c):
                if ch in E.FIVE[t]:
                    q = E.FIVE[t][ch]; m = c == ch; C[t][m] = np.searchsorted(q, s[m] + W) - np.searchsorted(q, s[m] - W)
        return C
    for b, t in enumerate(TFS):
        P = pd.read_csv(LAB.format(t=t), sep="\t", header=None); P = P[(P[8] >= 1.30103) & P[0].isin(CH)]
        c, s = P[0].values, (P[1] + P[9]).values.astype(np.int64); ok = black(c, s - 250, s + 250); c, s = c[ok], s[ok]
        C = cpm_window(c, s); own = C[t] * 1e6 / E.TOT[t]; pool = (sum(C.values()) - C[t]) * 1e6 / (TT - E.TOT[t]); sc = np.log2((own + 1) / (pool + 1))
        RAWC.append((b, t, c, s, sc, own))
    if SHARED:
        AL = pd.concat([pd.DataFrame({"block": b, "chrom": c, "summit": s}) for b, t, c, s, sc, own in RAWC], ignore_index=True); h2 = shared(AL, 250)
        ok2 = np.array([np.delete(h2[:, i], AL.block.values[i]).any() for i in range(len(AL))]); nt = 1 + np.array([np.delete(h2[:, i], AL.block.values[i]).sum() for i in range(len(AL))]); E.say(f"candidate sites of >= 2 of the 6 TFs: {dict(zip(TFS, np.bincount(AL.block.values[ok2], minlength=6)))}; number of TFs sharing a site (per TF site, 1-6): {np.bincount(nt, minlength=7)[1:].tolist()}")
    for b, t, c, s, sc, own in RAWC:
        if SHARED:
            m = ok2[(AL.block.values == b)]; c, s, sc, own = c[m], s[m], sc[m], own[m]
        key = own if LV == "L3" else sc; k = np.flatnonzero(sc >= CUT); k = k[np.lexsort((rg.random(len(k)), -key[k]))][:2000]
        kk = np.flatnonzero(sc >= CUT); CAND.append(pd.DataFrame({"block": b, "chrom": c[kk], "summit": s[kk]}))
        blocks.append(pd.DataFrame({"block": b, "chrom": c[k], "summit": s[k], "region": "raw", "padj": np.nan, "lfc": sc[k], "cand": len(c), "pass": int((sc >= CUT).sum())}))
    E.CTR_R = E.CTR
else:
    I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]; M = sp.load_npz(INP / "imp79_mdrop5.npz").tocsr()
    chrom = np.empty(N, object); pos = np.zeros(N, np.int64)
    for ch, (o, n) in off.items():
        chrom[o:o + n] = ch; pos[o:o + n] = np.arange(n) * 1000
    bins = np.flatnonzero(fmask & np.isin(chrom, CH)); bins = bins[black(chrom[bins], pos[bins], pos[bins] + 1000)]
    A = np.stack([M[k].toarray().ravel()[bins] / I["ncell"][k] for k in range(len(I["tf79"]))]); A /= A.mean(1, keepdims=True); tot = A.sum(0)
    for b, t in enumerate(TFS):
        k0 = I["tf79"].index(t); v = A[k0]; sc = np.log2((v + .05) / ((tot - v) / (len(A) - 1) + .05)); top = v >= np.quantile(v, .95)
        if SHARED:
            ntf = np.stack([A[I["tf79"].index(u)] >= np.quantile(A[I["tf79"].index(u)], .95) for u in TFS]).sum(0); top = top & (ntf >= 2)
            if b == 0: E.say(f"bins in the top 5% of >= 2 of the 6 TFs: {int((ntf >= 2).sum())}; bins by number of TFs (1-6): {np.bincount(ntf, minlength=7)[1:].tolist()}")
        key = v if LV == "L3" else sc; k = np.flatnonzero(top & (sc >= CUT)); k = k[np.lexsort((rg.random(len(k)), -key[k]))][:2000]
        kk = np.flatnonzero(top & (sc >= CUT)); CAND.append(pd.DataFrame({"block": b, "chrom": chrom[bins[kk]], "summit": pos[bins[kk]] + 500}))
        blocks.append(pd.DataFrame({"block": b, "chrom": chrom[bins[k]], "summit": pos[bins[k]] + 500, "region": bins[k], "padj": np.nan, "lfc": sc[k], "cand": int(top.sum()), "pass": int((top & (sc >= CUT)).sum())}))
    E.CTR = slice(30, 50)


R6 = pd.concat(blocks, ignore_index=True); blk = R6.block.values; c, s = R6.chrom.values, R6.summit.values.astype(np.int64)
W = 250 if ARM == "raw" else 0; hit = shared(R6, W)
CA = pd.concat(CAND, ignore_index=True); hc = shared(CA, W); cb = CA.block.values
E.say("ALL passing candidates before the 2,000 cap: n and % shared with >= 1 other TF's candidates\n" + ", ".join(f"{t} {int((cb == b).sum())} ({100 * np.delete(hc[:, cb == b], b, 0).any(0).mean():.1f}%)" for b, t in enumerate(TFS)))
n = np.bincount(blk, minlength=6); J = np.full((6, 6), np.nan)
for a in range(6):
    for b in range(6):
        if n[a] and n[b]:
            sh = (hit[b, blk == a].sum() + hit[a, blk == b].sum()) / 2; J[a, b] = sh / (n[a] + n[b] - sh)
H = peak_hit(c, s - (250 if ARM == "raw" else 500), s + (250 if ARM == "raw" else 500))
ov = pd.DataFrame([dict(TF=t, pct_shared_all_candidates=100 * np.delete(hc[:, cb == b], b, 0).any(0).mean() if (cb == b).any() else np.nan, candidates=int(R6.cand[blk == b].iloc[0]) if n[b] else 0, passing=int(R6["pass"][blk == b].iloc[0]) if n[b] else 0, n=int(n[b]),
                        pct_shared=100 * np.delete(hit[:, blk == b], b, 0).any(0).mean() if n[b] else np.nan, pct_own_chip=100 * H[b, blk == b].mean() if n[b] else np.nan,
                        pct_any_chip=100 * H[:, blk == b].any(0).mean() if n[b] else np.nan, median_score=np.median(R6.lfc[blk == b]) if n[b] else np.nan) for b, t in enumerate(TFS)])
E.say(f"== {NAME}\n" + ov.round(2).to_string(index=False) + "\nJaccard between blocks\n" + pd.DataFrame(J, TFS, TFS).round(3).to_string()
      + "\n% of block sites with each ChIP peak (rows = ChIP)\n" + pd.DataFrame([[100 * H[i, blk == b].mean() if n[b] else np.nan for b in range(6)] for i in range(6)], TFS, [f"{t} sites" for t in TFS]).round(1).to_string())
CHIPRES = {}


def fit(CI, blk_):
    d = np.stack([np.nanmean(CI[i][:, E.CTR], 1) - np.nanmean(CI[i][:, FL], 1) for i in range(6)]); idx = [np.flatnonzero(blk_ == b) for b in range(6)]; pres = [b for b in range(6) if len(idx[b]) >= 5]
    Mx = np.array([[d[i, x].mean() if len(x) else np.nan for x in idx] for i in range(6)]); r = np.random.default_rng(2727); fst = np.zeros(6)
    for _ in range(1000):
        T = np.array([d[:, r.choice(x, len(x))].mean(1) if len(x) else np.full(6, np.nan) for x in idx]).T
        fst += np.array([b in pres and np.nanargmax(np.where(np.isin(range(6), pres), T[b], np.nan)) == b for b in range(6)])
    lab = blk_[blk_ < 6]; dd = d[:, blk_ < 6]
    def enr(l):
        m = np.array([[dd[i, l == b].mean() for b in pres] for i in pres]); return np.array([m[k, k] - np.delete(m[k], k).mean() for k in range(len(pres))])
    o = enr(lab); Z = np.array([enr(r.permutation(lab)) for _ in range(1000)]); pp = (1 + (Z >= o).sum(0)) / 1001
    p_, pn = E.chip_p(Mx, pres), E.chip_p(Mx, [b for b in pres if b]); CHIPRES.update(first=dict(zip(TFS, fst / 1000)), p=p_, pn=pn, enr=dict(zip([TFS[b] for b in pres], zip(o, pp))))
    E.say(f"[{NAME}] BULK CHIP centre - flank (rows = ChIP, cols = block)\n{pd.DataFrame(Mx, TFS, TFS).round(3).to_string()}\nown-first {CHIPRES['first']}; diagonal p {p_:.4f}, no CTCF {pn:.4f}\n"
          + "own block minus other blocks (log2), perm p: " + ", ".join(f"{t} {a:+.2f} ({b:.3f})" for t, (a, b) in CHIPRES["enr"].items()))
    return "bulk ChIP: own-first " + ", ".join(f"{t} {v:.2f}" for t, v in CHIPRES["first"].items()) + f"; p {p_:.3f}, no CTCF {pn:.3f}  (our columns are high by selection; sites may repeat across blocks)"


summ = []; Rw = pd.concat([R6.drop(columns=["cand", "pass"]), E.CTRL], ignore_index=True)
lv = {"L1": "fold >= 1.5", "L2": "fold >= 1.2 (main)", "L3": "no fold filter"}[LV]; src = "lab MACS2 peaks, our raw TF vs 78-TF pool" if ARM == "raw" else "1 kb imputed bins (top 5% own), TF vs other 78"
E.run(NAME, Rw, ("Round 28 shared" if SHARED else "Round 27 reverse") + f", {ARM}: up to 2,000 sites per TF from {src}, {lv}, sites NOT exclusive" + (", every site is a site of >= 2 of the 6 TFs" if SHARED else ""), True, summ, fit)
ov["chip_own_first"] = ov.TF.map(CHIPRES["first"]); ov["chip_own_minus_other"] = ov.TF.map(lambda t: CHIPRES["enr"].get(t, (np.nan, np.nan))[0]); ov["chip_perm_p"] = ov.TF.map(lambda t: CHIPRES["enr"].get(t, (np.nan, np.nan))[1])
ov["chip_diag_p"], ov["chip_diag_p_noCTCF"], ov["arm"], ov["level"] = CHIPRES["p"], CHIPRES["pn"], ARM, LV
S = pd.DataFrame(summ); ov = ov.merge(S[S.tracks == "raw"][["TF", "own_first", "p", "p_noCTCF"]].rename(columns={"own_first": "ours_raw_own_first", "p": "ours_raw_p", "p_noCTCF": "ours_raw_p_noCTCF"}), on="TF", how="left")
ov.to_csv(O / f"r27_summary_{NAME}.tsv", sep="\t", index=False, float_format="%.4f"); pd.DataFrame(J, TFS, TFS).to_csv(O / f"r27_jaccard_{NAME}.tsv", sep="\t", float_format="%.4f")
(O / f"r27_log_{NAME}.txt").write_text("\n".join(E.LOG)); E.say("done")
