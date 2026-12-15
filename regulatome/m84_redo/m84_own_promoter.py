# m84 (SPEC.md, "Promoter test with our own peaks"): genes with one of our peaks of the TF at the promoter, beside genes with a ChIP-seq peak there; share that responds to the knockdown against random genes with the same expression. Corrected matrix.
import sys; from multiprocessing import Pool
h = {"__name__": "chipboxes"}; s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_boxes.py").read(); exec(s[:s.index("M = {k: np.zeros_like(OK)")], h); G5 = h["g"]
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); s = s[:s.index("OUT = pd.DataFrame(")]
for a, b in (("l, q = M[i], OK[i] & ~M[i]", "l, q = M[i], OK[i] & ~M[i] & ~EX[i]"), ("return dict(TFs_with_list=k", "return dict(share=100 * ob / int(M[ii].sum()), same_share=100 * sm.mean() / int(M[ii].sum()), same_share_low=100 * np.percentile(sm, 2.5) / int(M[ii].sum()), same_share_high=100 * np.percentile(sm, 97.5) / int(M[ii].sum()), plain_share=100 * pl.mean() / int(M[ii].sum()), TFs_with_list=k")): assert s.count(a) == 1, a; s = s.replace(a, b)
exec(s); O2 = f"{R}/m84_redo/out/fold_change_distribution"; PL2 = f"{R}/m84_redo/plots/stage1_z2p5/fold_change_distribution/own_promoter_peak_control"; os.makedirs(PL2, exist_ok=True); GCH, GTS, NG_ = h["GCH"], h["GTS"], len(M8["genes"]); NO_ = np.zeros_like(OK)
def mine(t):  # per gene: largest own read count (summit +/- 250) and largest signal among our peaks (q <= 0.05) with the summit within 1 kb of the gene start
    P = pd.read_csv(f"{G5['V']}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 6, 8, 9], names=["c", "s", "v", "q", "off"]); P = P[P.q >= -np.log10(.05)]; c, p, v = P.c.values.astype(str), (P.s + P.off).values.astype(np.int64), P.v.values.astype(float); X, n = G5["ends"](f"{G5['FR']}/TF.{t}.bed.gz"); r = np.asarray(G5["cnt"](X, c, p - 250, p + 250)).astype(float); a = np.zeros((2, NG_))
    for ch in np.unique(c):
        q = np.flatnonzero(c == ch); q = q[np.argsort(p[q], kind="stable")]; m = np.flatnonzero(GCH[:NG_] == ch); lo, hi = np.searchsorted(p[q], GTS[m] - 1000), np.searchsorted(p[q], GTS[m] + 1000, "right")
        for j, x, y in zip(m, lo, hi):
            if y > x: a[0, j], a[1, j] = r[q[x:y]].max() + 1e-6, v[q[x:y]].max()
    return a, len(P)
def top(A, n): M = np.zeros_like(OK); [M[i].__setitem__((lambda k: k[np.argsort(-A[i, k], kind="stable")[:n]])(np.flatnonzero((A[i] > 0) & OK[i])), True) for i in range(len(TF))]; return M
if __name__ == "__main__":
    with Pool(8) as p: r = p.map(mine, TF)
    A, S_ = np.array([x[0][0] for x in r]), np.array([x[0][1] for x in r]); AC = np.zeros(OK.shape)
    for t in CH: AC[tl.index(t)] = h["prom"](t)
    AN, CN = (A > 0) & OK, (AC > 0) & OK; Q = np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True); assert (Q["tfs"].astype(str) == TF).all(); FD = OK & (Q["q_pooled"] <= .1); print("FDR targets", FD.sum()); np.savez_compressed(f"{O2}/own_promoter_sets.npz", tfs=TF, own_reads=A.astype(np.float32), own_signal=S_.astype(np.float32), chip=AC.astype(np.float32))
    TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; u19 = um(lambda t: True); u10 = np.isin(TF, TEN); u5 = u19 & u10; GR_ = (("69 TFs", s69), ("26 TFs, most targets", s26), ("19 ChIP TFs", u19), ("10 FDR TFs", u10), ("5 FDR TFs with ChIP-seq", u5)); JB = []
    for g, u in GR_:
        JB += [(g, u, "our promoter peak", f"top {n}", top(A, n), AN) for n in (200, 100, 500)] + [(g, u, "our promoter peak, by signal", "top 200", top(S_, 200), AN)]
        if "ChIP" in g: JB += [(g, u, "ChIP-seq promoter peak", f"top {n}", top(AC, n), CN) for n in (200, 100, 500)]
        JB += [(g, u, n, "top 1,000", M, NO_) for n, M in (("Binding-BC", LS["binding_bc"]["top 1,000"]), ("Old ABC", B0))]
    rows = []
    for tn, X in (("|z| >= 2.5", T), ("FDR 10 %", FD)):
        for j, (g, u, m, c, M, ex) in enumerate(JB): EX = ex; rows.append(dict(targets=tn, TFs=g, set=m, list=c, **test(u, M, X, 20261300 + j)))
    D_ = pd.DataFrame(rows); print("@@POOLED"); print(D_[["targets", "TFs", "set", "list", "TFs_with_list", "genes", "hits", "share", "same_share", "same_share_low", "same_share_high", "plain_share", "over_same", "same_low", "same_high", "same_p", "own_over_swapped", "swap_p", "own_over_swapped_same_expression", "swap_same_p", "median_expression_linked", "median_expression_not_linked"]].round(3).to_csv(sep="|", index=False))
    M2, C2 = top(A, 200), top(AC, 200); per_ = []
    for i in np.flatnonzero(u19 | u10):
        e = np.zeros(len(TF), bool); e[i] = True; x = dict(TF=TF[i], chip_TF=bool(u19[i]), FDR_TF=bool(u10[i]), peaks=r[i][1], genes_with_own_peak=int(AN[i].sum()), genes_with_ChIP_peak=int(CN[i].sum()), in_both=int((AN[i] & CN[i]).sum()), top200_shared=int((M2[i] & C2[i]).sum()))
        for k, X in (("z", T), ("fdr", FD)):
            for n, M, ex in (("own", M2, AN), ("chip", C2, CN)):
                if M[i].sum() < 10: continue
                EX = ex; q = test(e, M, X, 20261400 + i); x.update({f"{k}_{n}": q["share"], f"{k}_{n}_same": q["same_share"], f"{k}_{n}_low": q["same_share_low"], f"{k}_{n}_high": q["same_share_high"]})
        per_.append(x)
    W = pd.DataFrame(per_); print("@@PER_TF"); print(W.round(2).to_csv(sep="|", index=False))
    with pd.ExcelWriter(f"{O2}/own_promoter_peak_control.xlsx", engine="openpyxl") as w: D_.round(4).to_excel(w, sheet_name="pooled", index=False); W.round(3).to_excel(w, sheet_name="per_TF", index=False)
    f, ax = plt.subplots(1, 2, figsize=(8.8, 6.6), gridspec_kw=dict(width_ratios=[1, 1], wspace=.5))
    for a, k, tn, g, fl, ti in ((ax[0], "z", "|z| >= 2.5", "19 ChIP TFs", "chip_TF", "|z| ≥ 2.5"), (ax[1], "fdr", "FDR 10 %", "10 FDR TFs", "FDR_TF", "False discovery rate 10%")):
        w = W[W[fl]].sort_values(f"{k}_own", ascending=False, na_position="last"); P0 = [(g, f"All {len(w)} TFs", k == "z")] + ([] if k == "z" else [("5 FDR TFs with ChIP-seq", "5 TFs with ChIP-seq", True)]); y = np.arange(len(w)) + len(P0) + .4; get = lambda G, n: D_[(D_.targets == tn) & (D_.TFs == G) & (D_.set == n) & (D_.list == "top 200")].iloc[0]; O_ = [get(G, "our promoter peak") for G, _, _ in P0]; C_ = [get(G, "ChIP-seq promoter peak").share if z else 0 for G, _, z in P0]; ol = lambda c: [x[c] for x in O_]; yy = np.r_[np.arange(len(P0)), y]
        a.barh(yy - .26, np.r_[C_, w[f"{k}_chip"].fillna(0)], .25, color="#2E7D5B"); a.barh(yy, np.r_[ol("share"), w[f"{k}_own"].fillna(0)], .25, color="#D98C1F"); v = np.r_[ol("same_share"), w[f"{k}_own_same"].fillna(0)]; a.barh(yy + .26, v, .25, color="#BDBDBD"); a.errorbar(v, yy + .26, xerr=[v - np.r_[ol("same_share_low"), w[f"{k}_own_low"].fillna(0)], np.r_[ol("same_share_high"), w[f"{k}_own_high"].fillna(0)] - v], fmt="none", ecolor="black", elinewidth=.8)
        a.set_yticks(yy, [n for _, n, _ in P0] + list(w.TF), fontsize=10); [x.set_fontweight("bold") for x in a.get_yticklabels()[:len(P0)]]; a.set_ylim(yy[-1] + .6, -.6); a.set_xlabel("Genes that respond (%)", fontsize=11); a.set_title(ti, fontsize=12); a.tick_params(axis="y", length=0)
    f.legend([matplotlib.patches.Patch(color=c) for c in ("#2E7D5B", "#D98C1F", "#BDBDBD")], ["ChIP-seq promoter peak", "Our promoter peak", "Random, same expression"], frameon=False, ncol=3, loc="upper center", fontsize=10.5); f.subplots_adjust(left=.12, right=.98, top=.89, bottom=.085); f.savefig(f"{PL2}/promoter_peak_response.png", dpi=300); print("done")
