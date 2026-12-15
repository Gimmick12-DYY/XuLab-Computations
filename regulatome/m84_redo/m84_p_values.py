# m84 (SPEC.md, "P values from control cells"), step 2: p values, FDR per TF, guide agreement and Stage 1 on the FDR 10 % targets.
import sys, glob; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import norm
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out/p_values"; fs = sorted(glob.glob(f"{O}/draws_*.npz")); Q = [np.load(f, allow_pickle=True) for f in fs]; N = int(sum(q["n"] for q in Q)); GE = sum(q["ge"] for q in Q).astype(float); H = sum(q["hist"] for q in Q); SQ = sum(q["sq"] for q in Q); eb = Q[0]["expression_bin"]
M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); TF = M8["tfs"].astype(str); OK = M8["OK"]; A = np.where(OK, np.abs(np.nan_to_num(M8["Z"])), 0); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); print("draws", N, "files", len(fs)); assert len(fs) == 40
def bh(p):  # per TF, tested genes
    q = np.ones(OK.shape)
    for i in range(len(TF)): g = np.flatnonzero(OK[i]); o = g[np.argsort(p[i, g], kind="stable")]; v = np.minimum.accumulate((p[i, o] * len(g) / np.arange(1, len(g) + 1))[::-1])[::-1]; q[i, o] = np.minimum(v, 1)
    return q
P1 = np.where(OK, (GE + 1) / (N + 1), 1); P2 = np.ones(OK.shape)  # P2: the same draws, pooled over genes of similar expression (10 groups) within the TF
tail = H[:, :, ::-1].cumsum(2)[:, :, ::-1]; tot = H.sum(2)
for i in range(len(TF)): g = np.flatnonzero(OK[i]); P2[i, g] = (tail[i, eb[g], np.minimum((A[i, g] / .02).astype(int), H.shape[2] - 1)] + 1) / (tot[i, eb[g]] + 1)
W = np.load(f"{O}/rank_sum.npz", allow_pickle=True); PW, PC = [np.where(OK, 2 * norm.sf(np.abs(np.nan_to_num(W[k]))), 1) for k in ("z", "z_control")]
QV = {"control draws, per gene": bh(P1), "control draws, genes of similar expression pooled": bh(P2), "rank sum over cells": bh(PW), "rank sum, control cells as a fake knockdown": bh(PC)}; sd0 = np.sqrt(SQ.sum(1) / N / OK.sum(1)); n0 = {c: tail[:, :, int(round(c / .02))].sum(1) / N for c in (2, 2.5, 3)}
Z25 = A >= 2.5; print("@@RULES rule FDR targets TFs_with_50 median in_z2.5 share_of_z2.5")
for r, q in QV.items():
    for f in (.05, .1, .2): t = q <= f; n = t.sum(1); print(f"{r} | {f} | {n.sum()} | {(n >= 50).sum()} | {np.median(n)} | {(t & Z25).sum()} | {100 * (t & Z25).sum() / Z25.sum():.1f} %")
print("@@LISTS cutoff targets expected_from_control share")
for c in (2, 2.5, 3): t = (A >= c) & OK; print(c, int(t.sum()), round(n0[c].sum(), 1), f"{100 * n0[c].sum() / t.sum():.1f} %")
gz = np.load(f"{O}/guide_z.npz", allow_pickle=True); u = pd.DataFrame([x.split("|") for x in gz["units"].astype(str)], columns=["TF", "gene", "pair"]); u["cells"] = gz["cells"]; mult = u.groupby("TF").size()
E = A / sd0[:, None]; print("@@CALIBRATED z divided by the control-draw SD of the TF:", {c: int((E >= c).sum()) for c in (2, 2.5, 3)}); print("control-draw SD, TFs with one guide pair: median", round(np.median([s for s, t in zip(sd0, TF) if mult[t] == 1]), 3), "range", round(min(s for s, t in zip(sd0, TF) if mult[t] == 1), 3), round(max(s for s, t in zip(sd0, TF) if mult[t] == 1), 3))
T1, T2 = QV["control draws, per gene"], QV["control draws, genes of similar expression pooled"]; PT = pd.DataFrame(dict(TF=TF, guide_pairs=[int(mult[t]) for t in TF], cells=[int(u.cells[u.TF == t].sum()) for t in TF], control_SD=sd0, z2_5=Z25.sum(1), expected_z2_5=n0[2.5], false_share_pct=100 * n0[2.5] / np.maximum(Z25.sum(1), 1), calibrated_z2_5=(E >= 2.5).sum(1), gene_FDR5=(T1 <= .05).sum(1), gene_FDR10=(T1 <= .1).sum(1), gene_FDR20=(T1 <= .2).sum(1), pooled_FDR5=(T2 <= .05).sum(1), pooled_FDR10=(T2 <= .1).sum(1), pooled_FDR20=(T2 <= .2).sum(1), rank_sum_FDR10=(QV["rank sum over cells"] <= .1).sum(1), pooled_FDR10_in_z2_5=((T2 <= .1) & Z25).sum(1))); print("@@PER_TF"); print(PT.round(2).to_csv(sep="|", index=False))
print("@@GUIDES"); GR = []; g0 = {t: i for i, t in enumerate(TF)}
for t in mult.index[mult > 1]:
    if t not in g0: continue
    i = g0[t]; ix = np.flatnonzero(u.TF == t); zz = gz["z"][ix]; ok = OK[i]; c = np.corrcoef(zz[:, ok]); hit = Z25[i]; ps = (np.abs(zz) >= 2).sum(0)
    for a in range(len(ix)):
        for b in range(a + 1, len(ix)): za, zb = zz[a], zz[b]; s = ok & (np.abs(za) >= 2.5); s2 = ok & (np.abs(zb) >= 2.5); GR.append(dict(TF=t, a=f"{u.gene[ix[a]]} {int(u.pair[ix[a]]) + 1}", b=f"{u.gene[ix[b]]} {int(u.pair[ix[b]]) + 1}", cells_a=u.cells[ix[a]], cells_b=u.cells[ix[b]], r=c[a, b], targets_a=int(s.sum()), targets_b=int(s2.sum()), in_both=int((s & s2).sum()), expected_in_both=s.sum() * s2.sum() / ok.sum(), a_same_sign_in_b=100 * (np.sign(za[s]) == np.sign(zb[s])).mean()))
GR = pd.DataFrame(GR); print(GR.round(3).to_csv(sep="|", index=False))
def top(n): rk = np.where(OK, K[n], 0); return (rk > 0) & (rk <= 1000)
B0 = top("Current ABC"); s69 = B0.any(1); SC = []
for tn, T in (("|z| >= 2.5", Z25), ("FDR 10 %, per gene", T1 <= .1), ("FDR 10 %, pooled", T2 <= .1), ("calibrated |z| >= 2.5", E >= 2.5), ("rank sum FDR 10 %", QV["rank sum over cells"] <= .1)):
    T = T & OK
    for m, n in (("Old ABC", "Current ABC"), ("Binding-BC", "Own binding"), ("Denoised ATAC-BC", "Denoised ATAC")):
        L, t, ok = top(n)[s69], T[s69], OK[s69]; k = L.sum(1); h = int((L & t).sum()); e = (k * t.sum(1) / ok.sum(1)).sum(); HM = L.astype(np.float32) @ t.T.astype(np.float32); rng = np.random.default_rng(20261214); a = len(L); p = np.array([HM[rng.permutation(a), np.arange(a)].sum() for _ in range(10000)]); SC.append(dict(targets_rule=tn, model=m, targets=int(t.sum()), TFs_50=int((t.sum(1) >= 50).sum()), genes=int(k.sum()), hits=h, precision=100 * h / k.sum(), recall=100 * h / t.sum(), over_random=h / e, over_swapped=h / p.mean(), swap_p=(1 + (p >= h).sum()) / 10001))
SC = pd.DataFrame(SC); print("@@STAGE1"); print(SC.round(3).to_csv(sep="|", index=False))
np.savez_compressed(f"{O}/p_values.npz", tfs=TF, genes=M8["genes"], p_gene=P1.astype(np.float32), q_gene=T1.astype(np.float32), p_pooled=P2.astype(np.float32), q_pooled=T2.astype(np.float32), q_rank_sum=QV["rank sum over cells"].astype(np.float32))
with pd.ExcelWriter(f"{O}/p_values.xlsx", engine="openpyxl") as w: PT.round(4).to_excel(w, sheet_name="per_TF", index=False); GR.round(4).to_excel(w, sheet_name="guide_pairs", index=False); SC.round(4).to_excel(w, sheet_name="stage1", index=False)
print("done")
