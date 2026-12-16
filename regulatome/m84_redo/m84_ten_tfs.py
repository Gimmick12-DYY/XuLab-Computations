# m84 (SPEC.md, "The 10 usable TFs, one by one"): hits of each Stage 1 list and of the ChIP-seq links in the 10 TFs with 50 or more FDR 10 % targets, against random genes of the same expression and plain random genes.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); exec(s[:s.index("OUT = pd.DataFrame(")])
TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; FD = OK & (np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True)["q_pooled"] <= .1); MS = [("ChIP-seq ABC", CM)] + [(MOD[m][3], LS[m]["top 1,000"]) for m in MOD]; u_ = lambda l: np.isin(TF, l); rows = []
CHT = [t for t in TEN if t in CH]; GR = [(t, [t]) for t in TEN] + [("All 10", TEN), ("All 10 without NRF1", [t for t in TEN if t != "NRF1"]), ("5 with ChIP-seq", CHT)]
for xn, X in (("z2.5", T), ("FDR10", FD)):
    for k, (g, l) in enumerate(GR):
        for j, (m, M) in enumerate(MS):
            if m == "ChIP-seq ABC" and g.startswith("All"): continue
            u = u_(l)
            if not (M & u[:, None]).any(): continue
            r = test(u, M, X, 20262300 + 10 * k + j); rows.append(dict(targets=xn, TFs=g, model=m, list_genes=r["genes"], targets_total=int(X[u].sum()), hits=r["hits"], hit_pct=100 * r["hits"] / r["genes"], same_expression=r["same_expression"], over_same=r["over_same"], low=r["same_low"], high=r["same_high"], p=r["same_p"], plain=r["plain"], over_plain=r["over_plain"], plain_p=r["plain_p"], own_over_swapped=r["own_over_swapped_same_expression"], swap_p=r["swap_same_p"]))
D = pd.DataFrame(rows); print("@@TEN"); print(D.round(3).to_csv(sep="|", index=False)); D.to_csv(f"{R}/m84_redo/out/own_top1000/ten_tfs.tsv", sep="\t", index=False); print("done")
