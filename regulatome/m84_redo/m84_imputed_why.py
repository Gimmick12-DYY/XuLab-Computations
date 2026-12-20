# m84 (SPEC.md, "Added: why the imputed data link so many genes"), step 3. usage: build raw | build imp [atac] | score main | score atac
import sys; WY_A = sys.argv[:]; WY_B = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; WY_O = f"{WY_B}/out/imputed_why"; WY_Q = -__import__("math").log10(.05)
if WY_A[1] == "build":
    sys.argv = ["x", "build", WY_A[2]]; s_ = open(f"{WY_B}/m84_contact_rules.py").read(); s_ = s_[:s_.index("else:\n    W_ = CR_AV[2]")]; exec(s_[:s_.index("    def one(a_):")]); AT = len(WY_A) > 3
    WY_S = {"0": (f"{OB}/imputed_sites_signal", 0, WY_Q), "3": (f"{OB}/imputed_sites_signal", 5, 2), "4": (f"{OB}/imputed_sites_signal", 0, 5), "5": (f"{OB}/imputed_sites_signal", 0, 10)} if not AT else {v: (f"{WY_O}/sites_over_ATAC_{v}", 0, WY_Q) for v in ("6a", "6b")}
    AP = pd.read_csv("/work/users/d/y/dyy12/XuLab/data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2]).sort_values([0, 1])
    def touch(c, s, e, I):  # I: sorted, merged intervals per chromosome
        o = np.zeros(len(c), bool)
        for ch in np.unique(c):
            if ch in I: a, b = I[ch]; m = c == ch; j = np.searchsorted(a, e[m], "left") - 1; o[m] = (j >= 0) & (b[np.maximum(j, 0)] > s[m])
        return o
    def merged(c, s, e):
        I = {}
        for ch in np.unique(c): m = c == ch; q = np.argsort(s[m]); a, b = s[m][q], np.maximum.accumulate(e[m][q]); st = np.flatnonzero(np.r_[True, a[1:] > b[:-1]]); I[ch] = (a[st], b[np.r_[st[1:] - 1, len(a) - 1]])
        return I
    APM = merged(AP[0].values.astype(str), AP[1].values, AP[2].values)
    def isites(t, v):
        d_, p_, q_ = WY_S[v]; f = f"{d_}/{t}.summits.tsv.gz"
        if not os.path.exists(f): return None, None
        D = pd.read_csv(f, sep="\t"); K = D[(D.q >= q_) & (D.p > p_)]; K = K[MAP[K.bin.values]]
        if not len(K): return None, None
        z = K.groupby("bin").signal.max(); return bins_el(z.index.values), z.values / np.median(z.values)
    def one(a_):
        t, src, v = a_; i = TFS.index(t); E, a = sites(t, src) if src != "impq" else isites(t, v); r0 = dict(source=src, row=v, TF=t, peaks=0)
        if E is None or a is None: return t, src, v, None, r0
        k = np.flatnonzero(np.abs(E["d"]) <= 2e6); g, e, d = E["g"][k], E["el"][k], np.abs(E["d"][k]); act = np.sqrt(a * rpm("me3" if t in CR_RP else "ac", E["c"], E["s"], E["e"]))[e]; tk = OK[i][g]; ok = E["keep"][k] & tk; h1 = d <= 1e5; b = np.floor((E["s"] + E["e"]) / 2 / RES).astype(np.int64)[e] - TS[g] // RES; nb = np.abs(b) <= 1
        h = np.zeros(len(g)); h[h1] = np.nan_to_num(HIC[g[h1], b[h1] + HW]); oe = np.zeros(len(g)); oe[h1] = h[h1] / EXP[np.abs(b[h1])]; w = act * h * plw(d, GREF, SREF) / plw(d, GAM, SCA) * h1; F = ok & (w > 0) & (w >= .02 * np.bincount(g, w, nG)[g]) & (nb | (oe >= 1.5))
        s, x, y = (E["s"][e] - 250 < TS[g]) & (E["e"][e] + 250 > TS[g]), E["s"][e], E["e"][e]; e5 = (np.maximum(np.maximum(x - TS[g], TS[g] - y), 0) <= 5000) & tk; s_t = s & tk; gs = lambda f: np.bincount(g[f], minlength=nG) > 0; ps = lambda f: int((np.bincount(e[f], minlength=len(a)) > 0).sum()); G0, Gp, Gn = gs(F), gs(F & s), gs(F & nb & ~s)
        r0.update(peaks=len(a), peaks_linking=ps(F), genes=int(G0.sum()), tested=int(OK[i].sum()), by_own_promoter=int(Gp.sum()), by_near_peak=int((Gn & ~Gp).sum()), only_further=int((G0 & ~Gp & ~Gn).sum()), starts_with_peak_250bp=int(gs(s_t).sum()), starts_with_peak_5kb=int(gs(e5).sum()), peaks_250bp=ps(s_t), peaks_5kb=ps(e5), peaks_in_ATAC=int(touch(E["c"], E["s"], E["e"], APM).sum()))
        return t, src, v, {"all": G0, "1": gs(F & ~s), "2": gs(F & ~nb & ~s)}, r0
    setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(23)], float)
    JB = [(t, s, "0") for s in ("chip", "own") for t in (CT if s == "chip" else TFS)] if CR_M == "raw" else [(t, "impq", v) for v in WY_S for t in TFS]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    L = {}
    for t, s, v, o, _ in RS:
        for n, m in (o or {}).items():
            if n == "all" or v == "0": L.setdefault(f"{s}|{v if n == 'all' else n}", np.zeros((len(TFS), nG), bool))[TFS.index(t)] = m
    for s in ("chip", "own", "impq"):
        if f"{s}|0" in L: assert (L[f"{s}|0"] == np.load(CR_F.format("lists", CR_C, CR_SRC[s], "npz"), allow_pickle=True)["lists"]).all(), s; print(s, "row 0 equals the saved lists")
    W = pd.DataFrame([r for *_, r in RS]); n_ = f"{CR_M}{'_atac' if AT else ''}"; W.to_csv(f"{WY_O}/counts_{n_}.tsv", sep="\t", index=False); np.savez_compressed(f"{WY_O}/lists_{n_}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L); n18 = [t for t in CT if t != "ZNF768"]
    def line(q, nm): q = q[q.genes.fillna(0) > 0]; S = q.sum(numeric_only=True); M = lambda a_, b_: f"{100 * S[a_] / S[b_]:.1f} ({100 * (q[a_] / q[b_]).median():.1f})"; print("|".join([nm, str(len(q)), f"{q.peaks.median():.0f}", f"{q.genes.median():.0f}"] + [M(a_, "genes") for a_ in ("by_own_promoter", "by_near_peak", "only_further")] + [M(a_, "tested") for a_ in ("starts_with_peak_250bp", "starts_with_peak_5kb")] + [M(a_, "peaks") for a_ in ("peaks_250bp", "peaks_5kb", "peaks_in_ATAC", "peaks_linking")]))
    print("@@W1 pooled % (median of the TFs): source, row, TFs|TFs with a list|median peaks|median genes|linked by own promoter|by a near peak, not promoter|only by a peak further away|tested starts with a peak within 250 bp|within 5 kb|peaks within 250 bp of a tested start|within 5 kb|peaks in ATAC peaks|peaks that link")
    for (s, v), q in W.groupby(["source", "row"], sort=False):
        line(q[q.TF.isin(n18)], f"{s} row {v}, 18 ChIP TFs")
        if s != "chip": line(q, f"{s} row {v}, all TFs")
        else: line(q, f"{s} row {v}, 19 ChIP TFs")
    if not AT: print("@@W1TF"); print(W[W.row == "0"].to_csv(sep="|", index=False))
    if CR_M == "raw":
        CI = {t: merged(*(lambda E: (E["c"], E["s"], E["e"]))(sites(t, "chip")[0])) for t in n18}; print("@@CHIP sites of each TF inside the ChIP-seq peaks of that TF, % | mean % of the sites of the 17 others in the same ChIP-seq peaks | fold")
        for nm in ("ours raw q 0.05", "imputed q 0.05"):
            H = np.full((len(n18),) * 2, np.nan)
            for x, t in enumerate(n18):
                if nm[0] == "o":
                    E = sites(t, "own")[0]
                    if E is None or len(E["c"]) < 50: continue
                    c, s, e = E["c"], E["s"], E["e"]
                else:
                    D = pd.read_csv(f"{OB}/imputed_sites_signal/{t}.summits.tsv.gz", sep="\t"); D = D[D.q >= WY_Q].drop_duplicates("bin")
                    if len(D) < 50: continue
                    c = D.c.values.astype(str); m = D.summit.values // 1000 * 1000; s, e = m, m + 1000
                for y, u in enumerate(n18): H[x, y] = 100 * touch(c, s, e, CI[u]).mean()
            dg = np.diag(H).copy(); O_ = H.copy(); np.fill_diagonal(O_, np.nan); om = np.nanmean(O_, 0); f_ = dg / om; print(nm, "| median fold", round(float(np.nanmedian(f_)), 2), "| above 1.2 in", int((f_ > 1.2).sum()), "of", int(np.isfinite(f_).sum())); [print(f"{t}|{a_:.1f}|{b_:.1f}|{c_:.2f}") for t, a_, b_, c_ in zip(n18, dg, om, f_)]
else:
    c_ = open(f"{WY_B}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); import pandas as pd; T0 = T & OK; no = np.array(TF) != "ZNF768"; rt = lambda h, q: (h / q.mean(), h / np.percentile(q, 97.5), h / max(np.percentile(q, 2.5), .5)); PO = []; nt = OK.sum(1)
    RW = {"0": "0 as now", "1": "1 no own-promoter links", "2": "2 only beyond the neighbouring bin", "3": "3 p < 1e-5 and q < 1e-2", "4": "4 q < 1e-5", "5": "5 q < 1e-10", "6a": "6a over ATAC, total scaling", "6b": "6b over ATAC, scaled in ATAC peaks"}; FS = ("raw", "imp") if WY_A[2] == "main" else ("imp_atac",); y = 0
    for fn in FS:
        Z_ = np.load(f"{WY_O}/lists_{fn}.npz"); C = pd.read_csv(f"{WY_O}/counts_{fn}.tsv", sep="\t", dtype={"row": str}); assert (Z_["tfs"].astype(str) == np.array(TF)).all() and (Z_["genes"].astype(str) == M8["genes"].astype(str)).all()
        for k in Z_.files:
            if "|" not in k: continue
            s, v = k.split("|"); L = Z_[k] & OK; pc = C[(C.source == s) & (C.row == (v if v not in "12" else "0"))].set_index("TF").peaks
            for nm, u in (("18 ChIP TFs", u19 & no), ("19 ChIP TFs", u19), ("all TFs", no if s == "impq" else np.ones(len(TF), bool))):
                if (nm == "19 ChIP TFs" and s == "impq") or (nm == "all TFs" and s == "chip"): continue
                y += 1; ID = np.flatnonzero(u); H, S, m = draws(L, ID, T0, (20410000 if fn != "imp_atac" else 20420000) + 10 * y); H, S = np.asarray(H), np.asarray(S); q = S.sum(0); G, K, h = m.sum(), T0[ID].sum(), H.sum(); l = m[m > 0]; tg = L[ID].sum(0)[OK[ID].any(0)]; r = rt(h, q)
                PO.append(dict(source=s, row=RW[v], TFs=f"{len(ID)} {nm[3:] if nm[0] == '1' else nm}", lists=len(l), median_peaks=pc.reindex([TF[i] for i in ID]).fillna(0).median(), median_genes=np.median(l), of_tested_pct=100 * np.median(l) / np.median(nt[ID]), pairs=G, precision_pct=100 * h / G, random_precision=100 * q.mean() / G, recall_pct=100 * h / K, random_recall=100 * q.mean() / K, ratio=r[0], low=r[1], high=r[2], median_TFs_per_gene=np.median(tg)))
    P = pd.DataFrame(PO); P.to_csv(f"{WY_O}/rows_{WY_A[2]}.tsv", sep="\t", index=False); print("@@W2"); print(P.round(3).to_csv(sep="|", index=False))
print("done")
