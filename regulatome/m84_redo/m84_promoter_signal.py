# m84 (SPEC.md, "Own signal at the promoters"): what our reads show at genes with a ChIP-seq promoter peak, and genes ranked by own promoter reads over a background (the other TFs, or ATAC). Main transcript start, corrected matrix, |z| >= 2.5. Ranking for this check only; links unchanged.
_m = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_own_promoter_mane.py").read(); exec(_m[:_m.index("\nexec(_s)")]); exec(_s[:_s.index('if __name__ == "__main__":')]); from scipy.stats import rankdata
P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; ATAC = f"{R}/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz"; GC_ = GCH[:NG_].astype(str); GT_ = GTS[:NG_]; OKm = OK & ~NM1; O3 = f"{R}/m84_redo/out/promoter_signal"; os.makedirs(O3, exist_ok=True); PC = 1.0
def reads(f): X, n = G5["ends"](f); return np.asarray(G5["cnt"](X, GC_, GT_ - 1000, GT_ + 1001)).astype(float), n
def rho(a, b): return np.corrcoef(rankdata(a), rankdata(b))[0, 1]
def draws(i, l, q, rng):  # ND sets of genes of TF i drawn from q with the expression bins of l
    out = []
    for b in range(NB):
        n = int((l & (BIN[i] == b)).sum()); w = np.flatnonzero(q & (BIN[i] == b))
        if n: assert len(w) >= n; out.append(w[np.argpartition(rng.random((ND, len(w))), n - 1, axis=1)[:, :n]])
    return np.concatenate(out, 1)
if __name__ == "__main__":
    with Pool(8) as p: r = p.map(mine, TF, 1); cn = p.map(reads, [f"{G5['FR']}/TF.{t}.bed.gz" for t in P79] + [ATAC], 1)
    A = np.array([x[0][0] for x in r]); AC = np.zeros(OK.shape)
    for t in CH: AC[tl.index(t)] = h["prom"](t)
    AN, CN = (A > 0) & OKm, (AC > 0) & OKm; X9, n9 = np.array([c[0] for c in cn[:-1]]), np.array([c[1] for c in cn[:-1]], float); at, na = cn[-1]; pi = [P79.index(t) for t in TF]; W_ = X9[pi]; nt = n9[pi]; BG = X9.sum(0)[None] - W_; nb = n9.sum() - nt; own, oth, atc = 1e6 * W_ / nt[:, None], 1e6 * BG / nb[:, None], 1e6 * at / na
    print("reads per TF, median", int(np.median(nt)), "range", int(nt.min()), int(nt.max()), "ATAC", na, "| own reads at a promoter, median over genes, per TF: median", np.median(np.median(W_, 1)), "genes with >= 5 own reads per TF, median", np.median(((W_ >= 5) & OKm).sum(1)))
    def rk(S, m=5): return np.where((W_ >= m) & OKm, S, 0)
    SC = {"own reads": rk(W_), "B1 own / other TFs": rk((own + PC) / (oth + PC)), "B2 own / ATAC": rk((own + PC) / (atc[None] + PC)), "B1, 20 or more own reads": rk((own + PC) / (oth + PC), 20), "B2, 20 or more own reads": rk((own + PC) / (atc[None] + PC), 20)}
    np.savez_compressed(f"{O3}/promoter_reads.npz", tfs=np.array(P79), genes=M8["genes"], reads=X9.astype(np.int32), total=n9, atac=at, atac_total=na, chip=AC.astype(np.float32), chip_tfs=TF)
    u19 = um(lambda t: True); TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; u10 = np.isin(TF, TEN); Q = np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True); FD = OK & (Q["q_pooled"] <= .1)
    PR = np.full(OK.shape, np.nan)
    for i in range(len(TF)): e = np.flatnonzero(OKm[i]); PR[i, e] = 100 * rankdata(W_[i, e]) / len(e)
    C2, M2 = top(AC, 200) & OKm, top(np.where(OKm, A, 0), 200); rng = np.random.default_rng(20261401); ra, al = [], {k: [] for k in ("pk", "pr", "rv")}; i19 = list(np.flatnonzero(u19))
    ob = {k: [] for k in ("pk", "pr", "rp", "rn", "pkr", "pkn", "rv")}
    for i in i19:
        l = C2[i]; x = dict(TF=TF[i], own_reads_total=int(nt[i]), ChIP_top200=int(l.sum()), our_peak_pct=np.nan)
        if l.sum() >= 5:
            d = draws(i, l, OKm[i] & ~CN[i], rng); a, b = AN[i][d], PR[i][d]; y = l & T[i]; n = l & ~T[i]; pk = 100 * a.mean(1); md = np.median(b, 1); x.update(our_peak_pct=100 * AN[i, l].mean(), random_peak_pct=pk.mean(), random_peak_low=np.percentile(pk, 2.5), random_peak_high=np.percentile(pk, 97.5), rank_median=np.median(PR[i, l]), random_rank=md.mean(), random_rank_low=np.percentile(md, 2.5), random_rank_high=np.percentile(md, 97.5), responding=int(y.sum()), peak_pct_responding=100 * AN[i, y].mean() if y.any() else np.nan, peak_pct_not=100 * AN[i, n].mean(), rank_responding=np.median(PR[i, y]) if y.any() else np.nan, rank_not=np.median(PR[i, n])); al["pk"].append(a); al["pr"].append(b); ob["pk"].append(AN[i, l]); ob["pr"].append(PR[i, l]); ob["rp"].append(PR[i, y]); ob["rn"].append(PR[i, n]); ob["pkr"].append(AN[i, y]); ob["pkn"].append(AN[i, n])
        l = M2[i]; x["our_top200"] = int(l.sum())
        if l.sum() >= 5 and CN[i].any(): d = draws(i, l, OKm[i] & ~AN[i], rng); a = CN[i][d]; v = 100 * a.mean(1); x.update(ChIP_peak_pct=100 * CN[i, l].mean(), random_ChIP_pct=v.mean(), random_ChIP_low=np.percentile(v, 2.5), random_ChIP_high=np.percentile(v, 97.5)); al["rv"].append(a); ob["rv"].append(CN[i, l])
        e = OKm[i]; ab, ao, bo = rho(W_[i, e], AC[i, e]) if CN[i].any() else np.nan, rho(W_[i, e], BG[i, e]), rho(AC[i, e], BG[i, e]) if CN[i].any() else np.nan; x.update(rho_own_ChIP=ab, rho_own_other_TFs=ao, rho_ChIP_other_TFs=bo, rho_own_ChIP_given_others=(ab - ao * bo) / np.sqrt((1 - ao ** 2) * (1 - bo ** 2)), rho_own_ATAC=rho(W_[i, e], at[e])); ra.append(x)
    DA = pd.DataFrame(ra); print("@@A"); print(DA.round(2).to_csv(sep="|", index=False)); f = lambda v: f"{v.mean():.1f} ({np.percentile(v, 2.5):.1f}-{np.percentile(v, 97.5):.1f})"; c = {k: np.concatenate(v) for k, v in ob.items()}; D = {k: np.concatenate(v, 1) for k, v in al.items()}; PO = []
    for n, o, v in (("ChIP-seq top 200: share with our peak, %", 100 * c["pk"].mean(), f(100 * D["pk"].mean(1))), ("ChIP-seq top 200: median percentile of our reads", np.median(c["pr"]), f(np.median(D["pr"], 1))), (f"... that respond (n={len(c['rp'])}): share with our peak, %", 100 * c["pkr"].mean(), ""), (f"... that do not (n={len(c['rn'])}): share with our peak, %", 100 * c["pkn"].mean(), ""), ("... that respond: median percentile", np.median(c["rp"]), ""), ("... that do not: median percentile", np.median(c["rn"]), ""), ("Our top 200: share with a ChIP-seq peak, %", 100 * c["rv"].mean(), f(100 * D["rv"].mean(1)))): PO.append(dict(measure=n, value=round(o, 2), matched_random=v))
    DP = pd.DataFrame(PO); print("@@A_POOLED"); print(DP.to_csv(sep="|", index=False)); al9 = [rho(W_[i, OKm[i]], BG[i, OKm[i]]) for i in range(len(TF))]; print("own reads against the other TFs, 77 TFs: median rho", np.median(al9).round(3), "range", np.min(al9).round(3), np.max(al9).round(3))
    rows = []; j = 0
    for tn, X, gs in (("|z| >= 2.5", T, (("19 ChIP TFs", u19), ("69 TFs", s69), ("26 TFs, most targets", s26), ("10 FDR TFs", u10))), ("FDR 10 %", FD, (("10 FDR TFs", u10),))):
        for gn_, u in gs:
            sets = [(k, n, top(v, n), NM1[None] & OK) for k, v in SC.items() for n in ((200, 100, 500) if "20 or" not in k else (200,))] + [("our promoter peak", "top 200", M2, AN | NM1)] + ([("ChIP-seq promoter peak", n, top(np.where(OKm, AC, 0), n), CN | NM1) for n in (200, 100, 500)] if gn_ == "19 ChIP TFs" else [])
            for k, n, M, ex in sets: EX = ex; rows.append(dict(targets=tn, TFs=gn_, ranking=k, list=str(n).replace("top ", ""), **test(u, M, X, 20261500 + j))); j += 1
    DB = pd.DataFrame(rows); print("@@B"); print(DB[["targets", "TFs", "ranking", "list", "genes", "hits", "share", "same_share", "same_share_low", "same_share_high", "over_same", "same_low", "same_high", "own_over_swapped", "swap_p", "own_over_swapped_same_expression", "swap_same_p"]].round(3).to_csv(sep="|", index=False)); rows = []
    for i in np.flatnonzero(u19 | np.isin(TF, ["E4F1", "NRF1", "NME2", "DNMT1", "ZNF746"])):
        e = np.zeros(len(TF), bool); e[i] = True; x = dict(TF=TF[i], own_reads_total=int(nt[i]), genes_5_reads=int((SC["own reads"][i] > 0).sum()), ChIP_top200=int(C2[i].sum()))
        for k, v in list(SC.items())[:3] + [("ChIP-seq", np.where(OKm, AC, 0))]:
            M = top(v, 200); s_ = k.split(" ")[0]; x[f"{s_}_shared"] = int((M[i] & C2[i]).sum()); x[f"{s_}_shared_by_chance"] = M[i].sum() * C2[i].sum() / OKm[i].sum(); EX = CN | NM1 if k == "ChIP-seq" else NM1[None] & OK
            if M[i].sum() >= 5: q = test(e, M, T, 20261700 + i); x.update({f"{s_}_pct": q["share"], f"{s_}_random": q["same_share"], f"{s_}_low": q["same_share_low"], f"{s_}_high": q["same_share_high"], f"{s_}_median_reads": np.median(W_[i, M[i]])})
        rows.append(x)
    DT = pd.DataFrame(rows); print("@@PER_TF"); print(DT.round(1).to_csv(sep="|", index=False)); s_ = DT[DT.ChIP_top200 > 0]; print("@@SHARED with the ChIP-seq top 200, sum:", {k: (int(s_[f"{k}_shared"].sum()), round(s_[f"{k}_shared_by_chance"].sum(), 1)) for k in ("own", "B1", "B2")})
    with pd.ExcelWriter(f"{O3}/own_promoter_signal_checks.xlsx", engine="openpyxl") as w: [d.round(3).to_excel(w, sheet_name=n, index=False) for n, d in (("A_pooled", DP), ("A_per_TF", DA), ("B_rankings", DB), ("B_per_TF", DT))]
    print("done")
