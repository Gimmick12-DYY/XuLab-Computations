# m84 (SPEC.md, "Random genes with the same expression, all models"): hits of every Stage 1 list against random tested genes, plain and with the same control expression; own against swapped lists with the same correction.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_stage1_z2p5.py").read(); exec(s[:s.index("G = {\"69 TFs\"")]); M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z = np.where(OK, np.abs(np.nan_to_num(M8["Z"])), 0); T2, T = OK & (Z >= 2), OK & (Z >= ZC); assert T.sum() == 22304; C = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["control"]; ND = 1000; NB = 20; tl = list(TF)
L = np.load(f"{R}/m85_weak_signal/out/hg38_fix/chip_abc_lists.npz", allow_pickle=True); CH = {k.split("|")[1]: L[k] for k in L.files if k.startswith(("a3", "b "))}; assert len(CH) == 19; CM = np.zeros_like(OK)
for t, v in CH.items(): CM[tl.index(t)] = (v > 0) & OK[tl.index(t)]
BIN = np.full(OK.shape, -1)
for i in range(len(TF)): e = np.flatnonzero(OK[i]); BIN[i, e] = pd.qcut(pd.Series(C[i, e]).rank(method="first"), NB, labels=False).values
good = ["CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777", "ZNF282", "FOXK1", "MBD3", "RBPJ", "ZNF143", "ZNF768"]; um = lambda f: np.array([t in CH and f(t) for t in TF]); JOB = []
for c in ("top 1,000", "top 25 %", "top 10 %", "top 5 %"): JOB += [("69 TFs", s69, MOD[m][3], c, LS[m][c]) for m in MOD]
for c in ("top 1,000", "top 10 %"): JOB += [("26 TFs, most targets", s26, MOD[m][3], c, LS[m][c]) for m in MOD]
for n, u in (("19 ChIP TFs", um(lambda t: True)), ("18 ChIP TFs, no CTCF", um(lambda t: t != "CTCF")), ("11 strong ChIP TFs", um(lambda t: t in good))): JOB += [(n, u, l, "top 1,000", M) for l, M in (("ChIP-seq ABC", CM), ("Binding-BC", LS["binding_bc"]["top 1,000"]), ("Old ABC", B0))]
def test(u, M, X, seed):
    rng = np.random.default_rng(seed); pl, sm = np.zeros(ND), np.zeros(ND); ob = 0; lc, nc = [], []; ii = np.flatnonzero(u & M.any(1)); E = np.zeros((len(ii),) * 2); H = np.zeros_like(E)
    for i in ii:
        l, q = M[i], OK[i] & ~M[i]; n = int(l.sum()); ob += int((l & X[i]).sum()); a = int((q & X[i]).sum()); pl += rng.hypergeometric(a, int(q.sum()) - a, n, ND); lc.append(np.median(C[i, l])); nc.append(np.median(C[i, q]))
        for b in range(NB):
            z = BIN[i] == b; nk = int((l & z).sum()); w = q & z; a, m = int((w & X[i]).sum()), int(w.sum())
            if nk: sm += rng.hypergeometric(a, m - a, nk, ND) if nk <= m else rng.binomial(nk, a / m if m else X[i][z].mean(), ND)
    for y, j in enumerate(ii):  # list of TF i against the targets of TF j; expected from the expression bins of j
        rt = np.bincount(BIN[j][OK[j]], X[j][OK[j]], NB) / np.bincount(BIN[j][OK[j]], minlength=NB); w = M[ii] & OK[j]; H[:, y] = (w & X[j]).sum(1); E[:, y] = np.where(w, rt[np.maximum(BIN[j], 0)], 0).sum(1)
    k = len(ii); rng = np.random.default_rng(20261214); pr = [rng.permutation(k) for _ in range(10000)]; ar = np.arange(k); h = np.array([H[p, ar].sum() for p in pr]); e = np.array([E[p, ar].sum() for p in pr]); o, oe = np.trace(H), np.trace(E); rr = (o / oe) / (h / e)
    f = lambda v: (ob / v.mean(), ob / np.percentile(v, 97.5), ob / np.percentile(v, 2.5), (1 + (v >= ob).sum()) / (ND + 1)); p, m = f(pl), f(sm); return dict(TFs_with_list=k, genes=int(M[ii].sum()), hits=ob, plain=pl.mean(), same_expression=sm.mean(), over_plain=p[0], plain_low=p[1], plain_high=p[2], plain_p=p[3], over_same=m[0], same_low=m[1], same_high=m[2], same_p=m[3], own_over_swapped=o / h.mean(), swap_p=(1 + (h >= o).sum()) / 10001, own_over_swapped_same_expression=rr.mean(), swap_same_p=(1 + (h / e >= o / oe).sum()) / 10001, median_expression_linked=np.median(lc), median_expression_not_linked=np.median(nc))
OUT = pd.DataFrame([dict(targets=f"|z| >= {z}", TFs=g, model=m, list=c, **test(u, M, X, 20261230 + j)) for z, X in ((2.5, T), (2, T2)) for j, (g, u, m, c, M) in enumerate(JOB)]); print("@@MATCHED"); print(OUT.round(3).to_csv(sep="|", index=False))
x = np.array([np.bincount(BIN[i][OK[i]], T[i][OK[i]], NB) / np.bincount(BIN[i][OK[i]], minlength=NB) for i in range(len(TF))]).mean(0) * 100; print("targets per expression bin, %, low to high:", x.round(2))
from openpyxl import load_workbook
with pd.ExcelWriter(f"{O}/stage1_z2p5.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w: OUT.round(4).to_excel(w, sheet_name="expression_matched_random", index=False)
print("done")
