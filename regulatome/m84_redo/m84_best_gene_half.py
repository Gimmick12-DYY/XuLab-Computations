# m84 (SPEC.md, "Added: best gene plus half as strong, with the re-called ChIP-seq peaks"). usage: build raw (ChIP-seq and ours) | build imp | score chip_recalled | score raw_q0.05 | score imputed_unmasked_q0.05
import sys; AV = sys.argv[:]; HB_BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; HB_OUT = f"{HB_BD}/out/binding_histone"; HB_RP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; HB_RULE = "hard 100 kb, share 0.02"; HB_FILE = HB_OUT + "/{}_best_gene_plus_half_as_strong_{}.{}"; HB_SRC = {"chip": "chip_recalled", "own": "raw_q0.05", "impq": "imputed_unmasked_q0.05"}
if AV[1] == "build":
    HB_MD = AV[2]; sys.argv = ["x", HB_MD]; s_ = open(f"{HB_BD}/m84_link_strength_floor.py").read(); s_ = s_[:s_.index('\nif __name__ == "__main__":') + 1]; a_ = "w[q].astype(np.float32), hard)"; assert s_.count(a_) == 1; exec(s_.replace(a_, "w[q], e[q], hard)"))
    HB_7 = ["CTCF", "MAZ", "SETDB1", "ZBTB7A", "ZIC2", "ZNF768", "ZNF777"]
    if HB_MD == "raw":
        for t in HB_7:
            f = f"{HB_BD}/out/chip_recall/{t}_recalled_peaks.narrowPeak"; assert os.path.getsize(f)
            if t in GA_: GA_[t] = (GA_[t][0], f, "narrow", GA_[t][3])
            else: GB_[t] = ([f], GB_[t][1])
    def one(a):
        t, s, o = job(a); E, B = np.zeros(nG, bool), np.zeros(nG, bool); r = dict(TF=t, peaks=0, peaks_with_a_link=0, links_every=0, links_half=0, peaks_with_2_or_more_genes_every=0, peaks_with_2_or_more_genes_half=0)
        if o is None: return s, r, E, B
        act, g, d, w, e, h = o["me3" if t in HB_RP else "ac"]; g, e, w = g[h], e[h], w[h]; mx = np.zeros(len(act)); np.maximum.at(mx, e, w); m = w >= .5 * mx[e]; E[g] = True; B[g[m]] = True; n, k = np.bincount(e, minlength=len(act)), np.bincount(e[m], minlength=len(act)); r.update(peaks=len(act), peaks_with_a_link=int((n > 0).sum()), links_every=len(g), links_half=int(m.sum()), peaks_with_2_or_more_genes_every=int((n > 1).sum()), peaks_with_2_or_more_genes_half=int((k > 1).sum())); assert ((n > 0) == (k > 0)).all(); return s, r, E, B
    setup(); MK = {m: marks(f) for m, f in FM.items()}; HB_S = ("chip", "own") if HB_MD == "raw" else ("impq",)
    with Pool(min(NC, 20)) as p: RS = p.map(one, [(t, s) for s in HB_S for t in (CT if s == "chip" else TFS)], chunksize=1)
    ir = [TFS.index(t) for t in HB_RP]; Z = np.load(f"{HB_OUT}/lists_link_strength_six_{HB_MD}.npz", allow_pickle=True)
    for s in HB_S:
        X = [r for r in RS if r[0] == s]; E, B = np.zeros((len(TFS), nG), bool), np.zeros((len(TFS), nG), bool)
        for _, r, e, b in X: i = TFS.index(r["TF"]); E[i], B[i] = e, b
        if s == "chip": ref = np.load(f"{HB_BD}/out/chip_recall/lists_seven_recalled.npz", allow_pickle=True)["recalled"]
        else: ref = Z[f"{s}|ac|{HB_RULE}"].copy(); ref[ir] = Z[f"{s}|me3|{HB_RULE}"][ir]
        assert (E == ref).all(), s; assert not (B & ~E).any()
        if s == "own": assert (B == np.load(f"{HB_OUT}/lists_relative_links.npz", allow_pickle=True)["own|relative_0.5"]).all()
        n = HB_SRC[s]; f1, f2 = HB_FILE.format("lists", n, "npz"), HB_FILE.format("counts", n, "tsv"); assert not os.path.exists(f1); np.savez_compressed(f1, tfs=np.array(TFS), genes=np.array(UG).astype(str), every=E, half=B); pd.DataFrame([r[1] for r in X]).to_csv(f2, sep="\t", index=False); print(n, "every-gene lists equal the saved ones", "| lists", int(B.any(1).sum()))
else:
    HB_N = AV[2]; c_ = open(f"{HB_BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); import pandas as pd; HB_Z = np.load(HB_FILE.format("lists", HB_N, "npz"), allow_pickle=True); assert (HB_Z["tfs"].astype(str) == np.array(TF)).all() and (HB_Z["genes"].astype(str) == M8["genes"].astype(str)).all(); T0 = T & OK; HB_IMP = HB_N.startswith("imp"); no = np.array(TF) != "ZNF768"; sd = 20310000 + 10000 * list(HB_SRC.values()).index(HB_N); PO, PT = [], []; C = pd.read_csv(HB_FILE.format("counts", HB_N, "tsv"), sep="\t").set_index("TF"); rt = lambda h, q: (h / q.mean(), h / np.percentile(q, 97.5), h / max(np.percentile(q, 2.5), .5))
    for j, (g, u) in enumerate((("ChIP TFs", u19), ("all TFs", np.ones(len(TF), bool)))):
        if HB_N.startswith("chip") and j: continue
        u = u & no if HB_IMP else u; ID = np.flatnonzero(u); c = C.reindex([TF[i] for i in ID]).fillna(0)
        for k, K_ in (("every", "every gene per peak"), ("half", "best gene plus half as strong")):
            L = HB_Z[k] & OK; H, S, n = draws(L, ID, T0, sd + 1000 * j + (500 if k == "half" else 0)); H = np.asarray(H); q = S.sum(0); G, K, l, h = n.sum(), T0[ID].sum(), n[n > 0], H.sum(); f = full(L, u, T0, sd + 100 + 10 * j + (k == "half")); r = rt(h, q); PO.append(dict(source=HB_N, TFs=f"{len(ID)} {g}", rule=K_, lists=len(l), median_genes=np.median(l), smallest=l.min(), largest=l.max(), pairs=G, knockdown_pairs=K, hits=h, precision_pct=100 * h / G, precision_random_pct=100 * q.mean() / G, recall_pct=100 * h / K, recall_random_pct=100 * q.mean() / K, ratio=r[0], low=r[1], high=r[2], own_over_swapped=f["own_over_swapped"], swap_p=f["swap_p"], peaks_with_2_or_more_genes_pct=100 * c[f"peaks_with_2_or_more_genes_{k}"].sum() / c.peaks_with_a_link.sum()))
            if not j:
                for y, i in enumerate(ID): t0 = T0[i].sum(); r = rt(H[y], S[y]) if n[y] and S[y].mean() > 0 else (np.nan,) * 3; PT.append(dict(source=HB_N, TF=TF[i], rule=K_, genes=n[y], knockdown_genes=t0, hits=H[y], precision_pct=100 * H[y] / n[y] if n[y] else np.nan, precision_random_pct=100 * S[y].mean() / n[y] if n[y] else np.nan, recall_pct=100 * H[y] / t0 if t0 else np.nan, recall_random_pct=100 * S[y].mean() / t0 if t0 else np.nan, ratio=r[0], low=r[1], high=r[2]))
    PO, PT = pd.DataFrame(PO), pd.DataFrame(PT); PO.to_csv(HB_FILE.format("rows", HB_N, "tsv"), sep="\t", index=False); PT.to_csv(HB_FILE.format("rows_per_TF", HB_N, "tsv"), sep="\t", index=False); print("@@POOL"); print(PO.round(3).to_csv(sep="|", index=False)); print("@@TF"); print(PT[PT.rule.str.startswith("best")].round(2).drop(columns=["source", "rule"]).to_csv(sep="|", index=False))
print("done")
