# m84 (SPEC.md, "Binding x histone marks"), step 2: top 1,000 lists of every version against the knockdowns, the 10 usable TFs, the repressive TFs (up / down) and the ChromHMM class of the elements.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); s = s[:s.index("OUT = pd.DataFrame(")]; a_ = "return dict(TFs_with_list=k,"; assert s.count(a_) == 1; exec(s.replace(a_, "return dict(q_same=np.percentile(sm, (50, 2.5, 97.5)), q_plain=np.percentile(pl, (50, 2.5, 97.5)), TFs_with_list=k,"))
import os; H_ = f"{R}/m84_redo/out/histone_variants"; NM = {"own": "Binding-BC", "ac": "Binding x H3K27ac", "me3": "Binding x H3K27me3", "both": "Binding x both marks"}; VS = [v for v in NM if os.path.exists(f"{H_}/links/{tl[0]}.{v}.npz")]; print("versions", VS)
GNM = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True)["genes"].astype(str); ZS = np.where(OK, np.nan_to_num(M8["Z"]), 0); FD = OK & (np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True)["q_pooled"] <= .1); TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]
RK = {}; LX = {}
for v in VS:
    M = np.zeros_like(OK)
    for i, t in enumerate(tl):
        z = dict(np.load(f"{H_}/links/{t}.{v}.npz")); g = z["gene"]; a = np.bincount(g, z["share"], OK.shape[1]); b = np.zeros(OK.shape[1]); np.maximum.at(b, g, z["reads"]); l = np.flatnonzero((np.bincount(g, minlength=OK.shape[1]) > 0) & OK[i]); r = np.random.default_rng(20261214 + i); o = l[np.lexsort((r.random(len(l)), -b[l], -np.round(a[l], 6)))][:1000]; M[i, o] = True; LX[v, t] = z
    RK[v] = M
K0 = LS["binding_bc"]["top 1,000"]; print("Binding-BC list rebuilt: genes", int(RK["own"].sum()), "delivered", int(K0.sum()), "in both", int((RK["own"] & K0).sum())); RK["own"] = K0
GR = {"all TFs": tl, "10 usable TFs": TEN, "10 usable TFs without NRF1": [t for t in TEN if t != "NRF1"], **{t: [t] for t in TEN}, "repressive TFs": [t for t in REP if t in tl]}; mk = lambda l: np.isin(TF, l); rows = []; print("repressive TFs without a knockdown", [t for t in REP if t not in tl])
def row(x, X, g, u, v, sd): r = test(u, RK[v], X, sd); qs, qp = r["q_same"], r["q_plain"]; n = int(X[u & RK[v].any(1)].sum()); return dict(targets=x, TFs=g, model=NM[v], TFs_with_list=r["TFs_with_list"], list_genes=r["genes"], targets_total=n, hits=r["hits"], precision_pct=100 * r["hits"] / r["genes"], recall_pct=100 * r["hits"] / max(n, 1), plain_median=qp[0], plain_low=qp[1], plain_high=qp[2], over_plain=r["over_plain"], plain_p=r["plain_p"], same_expression_median=qs[0], same_expression_low=qs[1], same_expression_high=qs[2], over_same=r["over_same"], ratio_low=r["same_low"], ratio_high=r["same_high"], same_p=r["same_p"], own_over_swapped=r["own_over_swapped_same_expression"], swap_p=r["swap_same_p"])
for x, X in (("z2.5", T), ("FDR10", FD)):
    for k, (g, l) in enumerate(GR.items()):
        if x == "FDR10" and g in ("all TFs", "repressive TFs"): continue
        for j, v in enumerate(VS):
            u = mk(l)
            if RK[v][u].any(): rows.append(row(x, X, g, u, v, 20262500 + 10 * k + j))
D = pd.DataFrame(rows); print("@@POOLED"); print(D.round(3).to_csv(sep="|", index=False))
PT = pd.DataFrame([dict(TF=t, model=NM[v], list_genes=int(RK[v][i].sum()), targets=int(T[i].sum()), hits=int((RK[v][i] & T[i]).sum()), precision_pct=100 * (RK[v][i] & T[i]).sum() / max(RK[v][i].sum(), 1), recall_pct=100 * (RK[v][i] & T[i]).sum() / max(T[i].sum(), 1), target_share_all_genes_pct=100 * T[i].sum() / OK[i].sum(), shared_with_Binding_BC=int((RK[v][i] & K0[i]).sum())) for i, t in enumerate(tl) for v in VS])
print("@@SHARED median genes shared with Binding-BC", PT[PT.list_genes > 0].groupby("model").shared_with_Binding_BC.median().to_dict(), "list size", PT[PT.list_genes > 0].groupby("model").list_genes.median().to_dict())
rng = np.random.default_rng(20262600); w = rng.integers(0, len(tl), (2000, len(tl))); h0, n0 = (K0 & T).sum(1), K0.sum(1); print("@@AGAINST Binding-BC, resampling TFs: difference in precision (points), low, high")
DF = []
PR = []  # every TF against its own random genes
for i, t in enumerate(tl):
    for j, v in enumerate(VS):
        if RK[v][i].any(): r = row("z2.5", T, t, mk([t]), v, 20262800 + 10 * i + j); PR.append({k: r[k] for k in ("TFs", "model", "list_genes", "targets_total", "hits", "same_expression_median", "same_expression_low", "same_expression_high", "over_same", "same_p", "plain_median", "plain_low", "plain_high", "over_plain")})
PR = pd.DataFrame(PR); print("@@PERTF"); [print(f"{q.TFs}|{q.model}|{q.list_genes}|{q.hits}|{q.same_expression_median:g} ({q.same_expression_low:g}-{q.same_expression_high:g})") for q in PR.itertuples()]; print("@@PERTF_END")
for v in VS: q = PR[PR.model == NM[v]]; print("above the matched random range:", NM[v], int((q.hits > q.same_expression_high).sum()), "below:", int((q.hits < q.same_expression_low).sum()), "of", len(q))
for v in VS[1:]: h, n = (RK[v] & T).sum(1), RK[v].sum(1); b = 100 * (h[w].sum(1) / n[w].sum(1) - h0[w].sum(1) / n0[w].sum(1)); DF.append(dict(model=NM[v], precision_difference=100 * (h.sum() / n.sum() - h0.sum() / n0.sum()), low=np.percentile(b, 2.5), high=np.percentile(b, 97.5), hits_difference=int(h.sum() - h0.sum()), TFs_more_hits=int((h > h0).sum()), TFs_fewer_hits=int((h < h0).sum()))); print(DF[-1])
UD = []; rng = np.random.default_rng(20262700); UP, DN = T & (ZS > 0), T & (ZS < 0); pool = {}
for t in [t for t in REP if t in tl]:
    i = tl.index(t)
    for v in VS:
        l = RK[v][i]; n = int(l.sum()); q = np.flatnonzero(OK[i] & ~l)
        if not n: continue
        dr = np.array([rng.choice(q, n, replace=False) for _ in range(ND)]); ru, rd_ = UP[i][dr].sum(1), DN[i][dr].sum(1); pool.setdefault(v, []).append((l & UP[i], l & DN[i], ru, rd_, UP[i].sum(), DN[i].sum(), n)); c = lambda p: f"{np.median(p):g} ({np.percentile(p, 2.5):g}-{np.percentile(p, 97.5):g})"
        UD.append(dict(TF=t, model=NM[v], list_genes=n, responding=int((l & T[i]).sum()), up=int((l & UP[i]).sum()), down=int((l & DN[i]).sum()), random_up=c(ru), random_down=c(rd_), all_genes_up=int(UP[i].sum()), all_genes_down=int(DN[i].sum())))
for v, p in pool.items(): ru, rd_ = sum(x[2] for x in p), sum(x[3] for x in p); UD.append(dict(TF="pooled", model=NM[v], list_genes=sum(x[6] for x in p), up=sum(int(x[0].sum()) for x in p), down=sum(int(x[1].sum()) for x in p), random_up=f"{np.median(ru):g} ({np.percentile(ru, 2.5):g}-{np.percentile(ru, 97.5):g})", random_down=f"{np.median(rd_):g} ({np.percentile(rd_, 2.5):g}-{np.percentile(rd_, 97.5):g})", all_genes_up=int(sum(x[4] for x in p)), all_genes_down=int(sum(x[5] for x in p)), responding=sum(int(x[0].sum() + x[1].sum()) for x in p)))
UD = pd.DataFrame(UD); print("@@UPDOWN"); print(UD.to_csv(sep="|", index=False))
CL = {"TssA": "promoter", "TssFlnk": "promoter", "TssFlnkU": "promoter", "TssFlnkD": "promoter", "TssBiv": "bivalent", "EnhBiv": "bivalent", "EnhA1": "enhancer", "EnhA2": "enhancer", "EnhG1": "enhancer", "EnhG2": "enhancer", "EnhWk": "enhancer", "ReprPC": "Polycomb", "ReprPCWk": "Polycomb", "Het": "heterochromatin", "ZNF/Rpts": "heterochromatin"}; CN = ["promoter", "bivalent", "enhancer", "Polycomb", "heterochromatin", "other"]
S_ = pd.read_csv(f"{R}/../data/HEK293T_chromHMM18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "x"]).sort_values(["c", "s"]); S_["k"] = [CN.index(CL.get(x, "other")) for x in S_.x]; SC_ = {c: (d.s.values, d.e.values, d.k.values) for c, d in S_.groupby("c")}
s3 = open(f"{R}/m38_link_rules/m38.py").read(); ns = {}; exec(s3[:s3.index("T25 = pd.read_csv")], ns); CG = ns["TSSc"].astype(str); assert (np.array(ns["UG"]).astype(str) == GNM).all()
def cls(c, a, b):
    o = np.full(len(a), CN.index("other"))
    for ch in np.unique(c):
        if ch not in SC_: continue
        S1, E1, K1 = SC_[ch]
        for m in np.flatnonzero(c == ch):
            i, j = np.searchsorted(E1, a[m], "right"), np.searchsorted(S1, b[m], "left")
            if j > i: o[m] = np.argmax(np.bincount(K1[i:j], np.minimum(E1[i:j], b[m]) - np.maximum(S1[i:j], a[m]), len(CN)))
    return o
CM_ = []
for v in VS:
    N_ = np.zeros((len(tl), len(CN)))
    for i, t in enumerate(tl): z = LX[v, t]; k = RK[v][i][z["gene"]]; N_[i] = np.bincount(cls(CG[z["gene"][k]], z["start"][k], z["end"][k]), minlength=len(CN)) if k.any() else 0
    for g, l in (("all TFs", tl), ("repressive TFs", REP), ("10 usable TFs", TEN), *((t, [t]) for t in REP if t in tl)): n = N_[mk(l)].sum(0); CM_.append(dict(TFs=g, model=NM[v], links=int(n.sum()), **{c: 100 * x / max(n.sum(), 1) for c, x in zip(CN, n)}))
CM_ = pd.DataFrame(CM_); print("@@CHROMHMM"); print(CM_.round(1).to_csv(sep="|", index=False)); BC = pd.read_csv(f"{H_}/build_counts.tsv", sep="\t"); BC = BC[BC.TF.isin(tl)]; print("@@COUNTS median over TFs"); print(BC.median(numeric_only=True).round(1).to_string()); print("@@COUNTS sum"); print(BC.sum(numeric_only=True).round(1).to_string())
W = f"{H_}/binding_times_histone_marks_{'all' if len(VS) == 4 else 'H3K27ac_only'}.xlsx"
with pd.ExcelWriter(W, engine="openpyxl") as w:
    for d, n in ((D[D.targets == "z2.5"], "z_2p5_targets"), (D[D.targets == "FDR10"], "FDR_10pct_targets"), (pd.DataFrame(DF), "against_Binding_BC"), (PT, "per_TF"), (PR, "per_TF_against_random"), (UD, "repressive_TFs_up_down"), (CM_, "ChromHMM_of_linked_elements"), (BC, "dropped_elements")): d.replace([np.inf, -np.inf], np.nan).round(4).to_excel(w, sheet_name=n, index=False)
PT.to_csv(f"{H_}/per_tf.tsv", sep="\t", index=False); UD.to_csv(f"{H_}/up_down.tsv", sep="\t", index=False); print("done", W)
