# m84 (SPEC.md, "Added: one change at a time from the main rule"). usage: build chip | build own | build impq | score
import sys, os; SW_A = sys.argv[:]; SW_B = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; SW_D = f"{SW_B}/out/regulome_stage1"; SW_N = "parameter_sweep_one_change_at_a_time_dec20"; os.makedirs(SW_D, exist_ok=True); SW_SRC = {"chip": "ChIP-seq", "own": "our data", "impq": "imputed unmasked"}
SW_L = {"base": "base (main rule)", "P1_0.05": "share 0.05", "P1_0.1": "share 0.10", "P1_0.2": "share 0.20", "P2_50": "window 50 kb", "P2_250": "window 250 kb", "P2_500": "window 500 kb", "P2_1000": "window 1 Mb", "P3_1": "contact at least 1x", "P3_2": "contact at least 2x", "P3_3": "contact at least 3x", "P4_q0.01": "peaks q < 0.01", "P4_std": "peaks p < 1e-5 and q < 1e-2", "P4_q1e-5": "peaks q < 1e-5", "P4_q1e-10": "peaks q < 1e-10", "P5": "only peaks on a mark peak", "P6": "peak strength only, no mark", "P7_1": "no own-promoter links", "P7_2": "only beyond the neighbouring bin"}
SW_P4 = {"chip": {"P4_q1e-5": (0, 5), "P4_q1e-10": (0, 10)}, "own": {"P4_q0.01": (0, 2), "P4_std": (5, 2)}, "impq": {"P4_std": (5, 2), "P4_q1e-5": (0, 5), "P4_q1e-10": (0, 10)}}; SW_O = -__import__("math").log10(.05)
if SW_A[1] == "build":
    SW_S = SW_A[2]; sys.argv = ["x", "build", "imp" if SW_S == "impq" else "raw"]; s_ = open(f"{SW_B}/m84_contact_rules.py").read(); s_ = s_[:s_.index("else:\n    W_ = CR_AV[2]")]; exec(s_[:s_.index("    def one(a_):")])
    def ivs(f):
        D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2]).sort_values([0, 1]); I = {}
        for c, q in D.groupby(0): a, b = q[1].values, np.maximum.accumulate(q[2].values); st = np.flatnonzero(np.r_[True, a[1:] > b[:-1]]); I[str(c)] = (a[st], b[np.r_[st[1:] - 1, len(a) - 1]])
        return I
    MP = {"ac": ivs(f"{SW_B}/out/super_enhancers/h3k27ac_hek293t_peaks.narrowPeak"), "me3": ivs("/work/users/d/y/dyy12/XuLab/data/benchmark_alternatives/geo/CTCF/GSM3715318_H3K27me3_CT_peaks.bed.gz")}
    def touch(E, I):
        o = np.zeros(len(E["c"]), bool)
        for ch in np.unique(E["c"]):
            if ch in I: a, b = I[ch]; m = E["c"] == ch; j = np.searchsorted(a, E["e"][m], "left") - 1; o[m] = (j >= 0) & (b[np.maximum(j, 0)] > E["s"][m])
        return o
    def cut_sites(t, p_, q_):
        if SW_S == "impq":
            f = f"{OB}/imputed_sites_signal/{t}.summits.tsv.gz"
            if not os.path.exists(f): return None, None
            D = pd.read_csv(f, sep="\t"); K = D[(D.q >= q_) & (D.p > p_)]; K = K[MAP[K.bin.values]]
            if not len(K): return None, None
            z = K.groupby("bin").signal.max(); return bins_el(z.index.values), z.values / np.median(z.values)
        if SW_S == "own": fs, kd = [f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"], "narrow"
        else: fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow")
        S = []
        for f in fs:
            if not (os.path.exists(f) and os.path.getsize(f)): continue
            D = pd.read_csv(f, sep="\t", header=None); assert kd == "narrow" and D.shape[1] == 10 and (D[8] >= 0).all(), (t, f); c, s, v = peaks(f, kd); k = (D[7].values > p_) & (D[8].values > q_); S += [(c[k], s[k], v[k])] if k.any() else []
        if not S: return None, None
        E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); return E, (peak_activity(E, S) if E is not None else None)
    def links(t, E, a):  # one set of peaks -> function (share, window, contact, activity) -> links
        i = TFS.index(t); k = np.flatnonzero(np.abs(E["d"]) <= 1e6); g, e, d = E["g"][k], E["el"][k], np.abs(E["d"][k]); ok = E["keep"][k] & OK[i][g]; b = np.floor((E["s"] + E["e"]) / 2 / RES).astype(np.int64)[e] - TS[g] // RES; nb = np.abs(b) <= 1; slf = (E["s"][e] - 250 < TS[g]) & (E["e"][e] + 250 > TS[g]); h = np.nan_to_num(HIC[g, b + HW]); x = EXP[np.abs(b)]; oe = np.where(x > 0, h / np.where(x > 0, x, 1), np.where(h > 0, np.inf, 0)); cw = h * plw(d, GREF, SREF) / plw(d, GAM, SCA)
        def f(share=.02, win=1e5, con=1.5, act=None): w = act[e] * cw * (d <= win); return ok & (w > 0) & (w >= share * np.bincount(g, w, nG)[g]) & (nb | (oe >= con))
        return f, g, e, nb, slf
    def one(t):
        mk = "me3" if t in CR_RP else "ac"; out = {}; E, a = sites(t, SW_S); SE = {"": (E, a)}; SE.update({v: cut_sites(t, *c) for v, c in SW_P4[SW_S].items()})
        for v, (E, a) in SE.items():
            if E is None or a is None:
                for s in ([v] if v else [s for s in SW_L if s[:2] != "P4"]): out[s] = (None, dict(peaks=0, peaks_on_mark=0, peaks_with_a_link=0, links=0))
                continue
            f, g, e, nb, slf = links(t, E, a); ac = np.sqrt(a * rpm(mk, E["c"], E["s"], E["e"])); tm = touch(E, MP[mk])
            if v: F = {v: f(act=ac)}
            else:
                F = {"base": f(act=ac), **{f"P1_{x}": f(share=x, act=ac) for x in (.05, .1, .2)}, **{f"P2_{x}": f(win=x * 1e3, act=ac) for x in (50, 250, 500, 1000)}, **{f"P3_{x}": f(con=x, act=ac) for x in (1, 2, 3)}, "P5": f(act=ac * tm), "P6": f(act=a)}; F["P7_1"] = F["base"] & ~slf; F["P7_2"] = F["base"] & ~nb & ~slf
            for s, m in F.items(): out[s] = (np.bincount(g[m], minlength=nG) > 0, dict(peaks=len(a), peaks_on_mark=int(tm.sum()), peaks_with_a_link=len(np.unique(e[m])), links=int(m.sum())))
        return t, out
    setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(203)], float); print("@@EXP typical Hi-C value at 5, 50, 100, 250, 500 kb, 1 Mb", EXP[[1, 10, 20, 50, 100, 200]].round(5), flush=True)
    with Pool(min(NC, 16)) as p: RS = p.map(one, CT if SW_S == "chip" else TFS, chunksize=1)
    L = {s: np.zeros((len(TFS), nG), bool) for s in SW_L if s in RS[0][1]}; rw = []
    for t, o in RS:
        for s, (m, q) in o.items():
            if m is not None: L[s][TFS.index(t)] = m
            rw.append(dict(TF=t, setting=s, **q))
    assert (L["base"] == np.load(CR_F.format("lists", CR_C, CR_SRC[SW_S], "npz"), allow_pickle=True)["lists"]).all(); W = np.load(f"{SW_B}/out/imputed_why/lists_{'imp' if SW_S == 'impq' else 'raw'}.npz"); assert (L["P7_1"] == W[f"{SW_S}|1"]).all() and (L["P7_2"] == W[f"{SW_S}|2"]).all()
    if SW_S == "impq": assert all((L[a_] == W[f"impq|{b_}"]).all() for a_, b_ in (("P4_std", "3"), ("P4_q1e-5", "4"), ("P4_q1e-10", "5")))
    else: C5 = np.load(f"{CR_O}/lists_contact_sweep_{SW_S}.npz", allow_pickle=True); kn = "ChIP-seq 19" if SW_S == "chip" else "ours 77"; assert (L["P3_1"] == C5[f"{kn}|3"]).all() and (L["P3_2"] == C5[f"{kn}|5"]).all()
    print("base, contact and W2 rows equal the saved lists"); np.savez_compressed(f"{SW_D}/{SW_N}_lists_{SW_S}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L); pd.DataFrame(rw).to_csv(f"{SW_D}/{SW_N}_counts_{SW_S}.tsv", sep="\t", index=False)
else:
    c_ = open(f"{SW_B}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); import pandas as pd; T0 = T & OK; TF_ = np.array(TF); nt = OK.sum(1); RP = np.isin(TF_, ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]); no = TF_ != "ZNF768"; ua = np.ones(len(TF), bool); PO, PT = [], {}
    rt = lambda h, q: (h / q.mean(), h / np.percentile(q, 97.5), h / max(np.percentile(q, 2.5), .5))
    for a_, (s, sn) in enumerate(SW_SRC.items()):
        Z_ = np.load(f"{SW_D}/{SW_N}_lists_{s}.npz"); C = pd.read_csv(f"{SW_D}/{SW_N}_counts_{s}.tsv", sep="\t").set_index(["setting", "TF"]); assert (Z_["tfs"].astype(str) == TF_).all() and (Z_["genes"].astype(str) == M8["genes"].astype(str)).all(); u0 = u19 if s == "chip" else no if s == "impq" else ua; ID = np.flatnonzero(u0); rows = []
        for b_, st in enumerate([x for x in SW_L if x in Z_.files]):
            L = Z_[st] & OK; H, S, m = draws(L, ID, T0, 20430000 + 10000 * a_ + 100 * b_); H, S = np.asarray(H), np.asarray(S); t0 = T0[ID].sum(1); c = C.loc[st].reindex(TF_[ID]).fillna(0)
            with np.errstate(all="ignore"): d = pd.DataFrame(dict(source=sn, setting=SW_L[st], TF=TF_[ID], peaks_input=c.peaks.values.astype(int), peaks_with_a_link=c.peaks_with_a_link.values.astype(int), links=c.links.values.astype(int), genes_linked=m, tested_genes=nt[ID], genes_linked_pct=100 * m / nt[ID], knockdown_genes=t0, hits=H, precision_pct=100 * H / m, random_precision_pct=100 * S.mean(1) / m, recall_pct=100 * H / t0, random_recall_pct=100 * S.mean(1) / t0))
            r = [rt(H[z], S[z]) if m[z] and S[z].mean() > 0 else (np.nan,) * 3 for z in range(len(ID))]; d["ratio"], d["ratio_low"], d["ratio_high"] = np.array(r).T; rows.append(d)
            for gn, u in (("ChIP TFs", u19), ("ChIP TFs, H3K27ac only", u19 & ~RP), ("all TFs", ua), ("all TFs, H3K27ac only", ~RP)):
                if (s == "chip" and gn[0] == "a") or ("only" in gn and st not in ("base", "P5")): continue
                k = u[ID]; q = S[k].sum(0); h, G, K = H[k].sum(), m[k].sum(), t0[k].sum(); v = rt(h, q); w = d[k]; w1 = w[w.genes_linked > 0]; tg = L[ID[k]].sum(0)[OK[ID[k]].any(0)]
                PO.append(dict(source=sn, TFs=f"{k.sum()} {gn}", setting=SW_L[st], TFs_with_a_list=len(w1), median_peaks_input=w.peaks_input.median(), median_peaks_with_a_link=w.peaks_with_a_link.median(), median_genes=w.genes_linked.median(), median_genes_pct=w.genes_linked_pct.median(), pairs=G, precision_pct=100 * h / G, random_precision_pct=100 * q.mean() / G, recall_pct=100 * h / K, random_recall_pct=100 * q.mean() / K, ratio=v[0], ratio_low=v[1], ratio_high=v[2], median_TF_precision_pct=w1.precision_pct.median(), median_TF_recall_pct=w1.recall_pct.median(), median_TF_ratio=w1.ratio.median(), median_TFs_per_gene=np.median(tg), mean_TFs_per_gene=tg.mean()))
        PT[s] = pd.concat(rows, ignore_index=True); PT[s].to_csv(f"{SW_D}/{SW_N}_{s.replace('impq', 'imputed').replace('own', 'our_data').replace('chip', 'ChIP-seq')}.tsv", sep="\t", index=False)
    P = pd.DataFrame(PO); P.to_csv(f"{SW_D}/{SW_N}_medians.tsv", sep="\t", index=False); print("@@POOL"); print(P.round(3).to_csv(sep="|", index=False)); CN = set(TF_[u19]); print("@@PERTF"); X = pd.concat(PT.values()); X = X[X.TF.isin(CN)]; print(X[["TF", "source", "setting", "peaks_input", "genes_linked"]].to_csv(sep="\t", index=False)); print("@@END")
    for s in PT: q = PT[s]; assert (q[q.setting == SW_L["base"]].genes_linked > 0).any()
    note = pd.DataFrame(dict(note=["One change at a time from the main rule. Base: the TF's own peaks; square root of peak strength x H3K27ac (H3K27me3 for EZH2, MTF2, PCGF6, RBBP4, RBBP7, SETDB1, HP1) x Hi-C value; within 100 kb; share 0.02 or more among the peaks of the TF; Hi-C value at least 1.5 times typical beyond the neighbouring 5 kb bin; every gene per peak.", "ChIP-seq: 19 TFs, peaks at p < 1e-5 and q < 1e-2, 7 ENCODE sets re-called. Our data: 77 TFs, peaks at q < 0.05. Imputed: unmasked version, 76 TFs (no file for ZNF768), peaks at q < 0.05.", "peaks_input: peaks put in, overlapping ones merged. genes_linked: tested genes with at least one link.", "Knockdown genes: |z| of 2.5 or more, all cells. Random: 1,000 sets of as many tested genes of the same expression. Ratio: hits over the random mean, range over the 2.5 and 97.5 percentiles.", "Only peaks on a mark peak: H3K27ac peaks SRX18002015/16; H3K27me3 peaks GSM3715318, only 6,003 peaks, so the rows of the 7 repressors are weak there.", "Peak strength only: no histone mark. The medians sheet has pooled precision, recall and ratio next to the medians over the TFs.", "Many settings are compared with the same knockdowns; single rows just above 1 are expected by chance."]))
    with pd.ExcelWriter(f"{SW_D}/{SW_N}.xlsx", engine="openpyxl") as w:
        for n, d in (("notes", note), ("medians", P), *((f"per TF, {SW_SRC[s]}", PT[s]) for s in PT)): d.round(3).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[y[0].column_letter], "width", 140 if n == "notes" else 30 if y[0].value in ("setting", "TFs") else 17) for y in ws.columns]
print("done")
