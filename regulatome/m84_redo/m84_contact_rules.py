# m84 (SPEC.md, "Added: contact at least 1.5 times typical, and loops as the only contact"). usage: build raw | build imp | score contact | score loops
import sys; CR_AV = sys.argv[:]; CR_BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; CR_O = f"{CR_BD}/out/binding_histone"; CR_F = CR_O + "/{}_{}_{}.{}"; CR_RP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; CR_SRC = {"chip": "chip_recalled", "own": "raw_q0.05", "impq": "imputed_unmasked_q0.05"}
CR_C = "contact_at_least_1.5_times_typical"; CR_L = {"loops_only_100kb": "loops only, within 100 kb", "loops_100kb_plus_near_peaks": "loops within 100 kb, plus peaks next to the gene start", "loops_2Mb_plus_near_peaks": "loops up to 2 Mb, plus peaks next to the gene start"}
if CR_AV[1] == "build":
    CR_M = CR_AV[2]; sys.argv = ["x", CR_M]; s_ = open(f"{CR_BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1])
    if CR_M == "raw":
        for t in ["CTCF", "MAZ", "SETDB1", "ZBTB7A", "ZIC2", "ZNF768", "ZNF777"]:
            f = f"{CR_BD}/out/chip_recall/{t}_recalled_peaks.narrowPeak"; assert os.path.getsize(f)
            if t in GA_: GA_[t] = (GA_[t][0], f, "narrow", GA_[t][3])
            else: GB_[t] = ([f], GB_[t][1])
    import textwrap; l_ = open(f"{CR_BD}/m84_loop_overlap.py").read(); exec(textwrap.dedent(l_[l_.index("    OKG = np.asarray(OK).any(0)"):l_.index("    X = loops()")])); X = loops()
    def sites(t, src):
        if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); return E, (peak_activity(E, S) if E is not None else None)
        if src == "own":
            f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
            if not (os.path.exists(f) and os.path.getsize(f)): return None, None
            P = pd.read_csv(f, sep="\t", header=None); P = P[P[8] >= -np.log10(.05)]
            if not len(P): return None, None
            c, p, v = P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float); E = regions(c, p); return E, (peak_activity(E, [(c, p, v)]) if E is not None else None)
        f = f"{OB}/imputed_sites_signal/{t}.summits.tsv.gz"
        if not os.path.exists(f): return None, None
        D = pd.read_csv(f, sep="\t"); K = D[D.q >= -np.log10(.05)]; K = K[MAP[K.bin.values]]
        if not len(K): return None, None
        z = K.groupby("bin").signal.max(); return bins_el(z.index.values), z.values / np.median(z.values)
    def one(a_):
        t, src = a_; i = TFS.index(t); E, a = sites(t, src); rs = [CR_C] + (list(CR_L) if src != "impq" else [])
        if E is None or a is None: return t, src, None, [dict(rule=r, TF=t, peaks=0, peaks_with_a_link=0, links=0, links_over_20kb=0, peaks_with_2_or_more_genes=0) for r in rs]
        k = np.flatnonzero(np.abs(E["d"]) <= 2e6); g, e, d = E["g"][k], E["el"][k], np.abs(E["d"][k]); act = np.sqrt(a * rpm("me3" if t in CR_RP else "ac", E["c"], E["s"], E["e"]))[e]; ok = E["keep"][k] & OK[i][g]; h1 = d <= 1e5; b = np.floor((E["s"] + E["e"]) / 2 / RES).astype(np.int64)[e] - TS[g] // RES; nb = np.abs(b) <= 1
        sh = lambda w: ok & (w > 0) & (w >= .02 * np.bincount(g, w, nG)[g]); h = np.zeros(len(g)); h[h1] = np.nan_to_num(HIC[g[h1], b[h1] + HW]); oe = np.zeros(len(g)); oe[h1] = h[h1] / EXP[np.abs(b[h1])]; F = {"now": sh(np.where(h1, act * E["C"][k], 0)), CR_C: sh(act * h * plw(d, GREF, SREF) / plw(d, GAM, SCA) * h1) & (nb | (oe >= 1.5))}
        if src != "impq": lp = on(PP, g.astype(np.int64), E["s"][e].astype(np.int64), E["e"][e].astype(np.int64)); assert not (lp & nb).any(); F.update(zip(CR_L, (sh(act * (lp & h1)), sh(act * ((lp & h1) | (nb & h1))), sh(act * (lp | (nb & h1))))))
        o, rw = {}, []
        for r, f in F.items():
            m, n = np.zeros(nG, bool), np.zeros(nG, bool); m[g[f]] = True; n[g[f & (d <= 20000)]] = True; o[r] = (m, n); u = np.bincount(e[f], minlength=len(a))
            if r != "now": rw.append(dict(rule=r, TF=t, peaks=len(a), peaks_with_a_link=int((u > 0).sum()), links=int(f.sum()), links_over_20kb=int((f & (d > 20000)).sum()), peaks_with_2_or_more_genes=int((u > 1).sum()), near_links_of_contact_rule=int((F[CR_C] & nb).sum()), near_links_same=int((F[CR_C] & nb & f).sum())))
        return t, src, o, rw
    setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(23)], float); print("@@EXP", " ".join(f"{v:.5f}" for v in EXP[[0, 1, 2, 4, 10, 20]]), flush=True); PP = partners(X, 5000)[1:]; SS = ("chip", "own") if CR_M == "raw" else ("impq",)
    with Pool(min(NC, 20)) as p: RS = p.map(one, [(t, s) for s in SS for t in (CT if s == "chip" else TFS)], chunksize=1)
    for s in SS:
        n = CR_SRC[s]; Y = [r for r in RS if r[1] == s]; ks = ["now", CR_C] + (list(CR_L) if s != "impq" else []); L = {r: [np.zeros((len(TFS), nG), bool) for _ in "ab"] for r in ks}
        for t, _, o, _ in Y:
            for r, (m, q) in (o or {}).items(): L[r][0][TFS.index(t)], L[r][1][TFS.index(t)] = m, q
        assert (L["now"][0] == np.load(f"{CR_O}/lists_best_gene_plus_half_as_strong_{n}.npz", allow_pickle=True)["every"]).all(), s
        if s != "impq": assert (L[CR_C][0] == np.load(f"{CR_O}/lists_contact_sweep_{s}.npz", allow_pickle=True)[f"{'ChIP-seq 19' if s == 'chip' else 'ours 77'}|4"]).all(), s
        C = pd.DataFrame([q for r in Y for q in r[3]])
        for r in ks[1:]: f = CR_F.format("lists", r, n, "npz"); assert not os.path.exists(f); np.savez_compressed(f, tfs=np.array(TFS), genes=np.array(UG).astype(str), lists=L[r][0], near=L[r][1]); C[C.rule == r].to_csv(CR_F.format("counts", r, n, "tsv"), sep="\t", index=False)
        print(n, "lists of the present rule equal the saved ones"); c = C.groupby("rule", sort=False)[[x for x in C if x not in ("rule", "TF")]].sum(); print("@@COUNTS", n); print(c.to_csv(sep="|"), flush=True)
else:
    W_ = CR_AV[2]; c_ = open(f"{CR_BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); import pandas as pd; T0 = T & OK; no = np.array(TF) != "ZNF768"; ua = np.ones(len(TF), bool); rt = lambda h, q: (h / q.mean(), h / np.percentile(q, 97.5), h / max(np.percentile(q, 2.5), .5))
    JB = [(r, s) for r in ([CR_C] if W_ == "contact" else CR_L) for s in (CR_SRC if W_ == "contact" else ("chip", "own"))]; AL = []
    for y, (r, s) in enumerate(JB):
        n = CR_SRC[s]; Z_ = np.load(CR_F.format("lists", r, n, "npz"), allow_pickle=True); assert (Z_["tfs"].astype(str) == np.array(TF)).all() and (Z_["genes"].astype(str) == M8["genes"].astype(str)).all(); L = Z_["lists"] & OK; C = pd.read_csv(CR_F.format("counts", r, n, "tsv"), sep="\t").set_index("TF"); PO, PT = [], []
        for j, (g, u) in enumerate((("ChIP TFs", u19), ("all TFs", ua))):
            if s == "chip" and j: continue
            u = u & no if s == "impq" else u; ID = np.flatnonzero(u); sd = (20360000 if W_ == "contact" else 20370000) + 2000 * y + 1000 * j; H, S, m = draws(L, ID, T0, sd); H, S = np.asarray(H), np.asarray(S); q = S.sum(0); G, K, l, h = m.sum(), T0[ID].sum(), m[m > 0], H.sum(); f = full(L, u, T0, sd + 500); v = rt(h, q); c = C.reindex([TF[i] for i in ID]).fillna(0); PO.append(dict(source=n, TFs=f"{len(ID)} {g}", rule=CR_L.get(r, "Hi-C value at least 1.5 times typical"), lists=len(l), median_genes=np.median(l), smallest=l.min(), largest=l.max(), pairs=G, links=int(c.links.sum()), only_beyond_20kb_pct=100 * (L & ~Z_["near"])[ID].sum() / G, knockdown_pairs=K, hits=h, precision_pct=100 * h / G, precision_random_pct=100 * q.mean() / G, recall_pct=100 * h / K, recall_random_pct=100 * q.mean() / K, ratio=v[0], low=v[1], high=v[2], own_over_swapped=f["own_over_swapped"], swap_p=f["swap_p"], peaks_with_2_or_more_genes_pct=100 * c.peaks_with_2_or_more_genes.sum() / max(c.peaks_with_a_link.sum(), 1)))
            if not j:
                for z, i in enumerate(ID): t0 = T0[i].sum(); v = rt(H[z], S[z]) if m[z] and S[z].mean() > 0 else (np.nan,) * 3; PT.append(dict(source=n, TF=TF[i], rule=PO[0]["rule"], genes=m[z], knockdown_genes=t0, hits=H[z], precision_pct=100 * H[z] / m[z] if m[z] else np.nan, precision_random_pct=100 * S[z].mean() / m[z] if m[z] else np.nan, recall_pct=100 * H[z] / t0 if t0 else np.nan, recall_random_pct=100 * S[z].mean() / t0 if t0 else np.nan, ratio=v[0], low=v[1], high=v[2]))
        PO, PT = pd.DataFrame(PO), pd.DataFrame(PT); PO.to_csv(CR_F.format("rows", r, n, "tsv"), sep="\t", index=False); PT.to_csv(CR_F.format("rows_per_TF", r, n, "tsv"), sep="\t", index=False); AL.append((PO, PT)); print("@@", n, r, flush=True)
    print("@@POOL"); print(pd.concat([a for a, _ in AL]).round(3).to_csv(sep="|", index=False))
    if W_ == "contact": print("@@TF"); print(pd.concat([b for _, b in AL]).drop(columns="rule").round(2).to_csv(sep="|", index=False))
print("done")
