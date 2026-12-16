# m84 (SPEC.md, "CV on the 10 usable TFs"): CV of the fold changes of our linked genes and the ChIP-seq linked genes against 1,000 plain and 1,000 expression-matched random sets of the same size.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_boxes_chip_ours_random.py").read(); exec(s[:s.index("def line(")]); from scipy.stats import fisher_exact
TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; FD = OK & (np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True)["q_pooled"] <= .1); MO = LS["binding_bc"]["top 1,000"]; FIVE = [t for t in TEN if t in CH]; rows = []; P = {}
def out(t, n, v, pl, sm): a, b = cv(pl, 1), cv(sm, 1); rows.append(dict(TFs=t, list=n, genes=len(v), CV=cv(v), plain_median=np.median(a), plain_low=np.percentile(a, 2.5), plain_high=np.percentile(a, 97.5), plain_p=(1 + (a >= cv(v)).sum()) / (ND + 1), same_expression_median=np.median(b), same_expression_low=np.percentile(b, 2.5), same_expression_high=np.percentile(b, 97.5), same_p=(1 + (b >= cv(v)).sum()) / (ND + 1)))
for t in TEN:
    i = tl.index(t); rng = np.random.default_rng(20262400 + i)
    for n, M in (("ChIP-seq", CM), ("ours", MO)):
        l = M[i] & OK[i]
        if not l.any(): continue
        q = OK[i] & ~l; P[t, n] = (F[i, l], F[i][plain(l, q, rng)], F[i][matched(i, l, q, rng)]); out(t, n, *P[t, n])
for g, T_, n in (("All 10", TEN, "ours"), ("5 with ChIP-seq", FIVE, "ChIP-seq"), ("5 with ChIP-seq", FIVE, "ours")): x = [P[t, n] for t in T_ if (t, n) in P]; out(g, n, *[np.concatenate([y[k] for y in x], min(k, 1)) for k in range(3)])
D = pd.DataFrame(rows); print("@@CV"); print(D.round(4).to_csv(sep="|", index=False)); D.to_csv(f"{R}/m84_redo/out/own_top1000/ten_tfs_cv.tsv", sep="\t", index=False)
for nm, X in (("FDR10", FD), ("z2.5", T)):  # ChIP-seq against ours directly, the 4 TFs where both lists have 1,000 genes
    u = [tl.index(t) for t in FIVE if t != "SETDB1"]; a, b = [(int((M[u] & OK[u] & X[u]).sum()), int((M[u] & OK[u]).sum())) for M in (CM, MO)]; print(nm, "ChIP", a, "ours", b, "Fisher p", round(fisher_exact([[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]])[1], 3), "shared genes", [int((CM[i] & MO[i] & OK[i]).sum()) for i in u])
print("done")
