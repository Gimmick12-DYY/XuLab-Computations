# m84 (SPEC.md, "More spread measures"): CV and SD, MAD of log2 fold change and mean |z| of linked genes against random genes with the same expression and plain random genes; corrected matrix.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); exec(s[:s.index("def test(")]); LF = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"].astype(np.float32); OF = f"{R}/m84_redo/out/fold_change_distribution"; PR = np.load(f"{OF}/chip_promoter_sets.npz"); assert (PR["tfs"].astype(str) == TF).all(); Z = Z.astype(np.float32); no = np.zeros_like(OK)
J = [(g, MOD[m][3], c, u, LS[m][c], no) for g, u in (("69 TFs", s69), ("26 TFs, most targets", s26)) for c in ("top 1,000", "top 10 %") for m in MOD] + [("19 ChIP TFs", n, "top 1,000", um(lambda t: True), M, no) for n, M in (("ChIP-seq ABC", CM), ("Binding-BC", LS["binding_bc"]["top 1,000"]), ("Old ABC", B0))] + [("19 ChIP TFs", "ChIP-seq promoter peak", "top 200", um(lambda t: True), PR["top200"], PR["any_peak"])]
NM = ["CV", "SD_log2", "MAD_log2", "mean_abs_z"]
def ms(x, z):  # rows = draws
    f = np.exp2(x); md = np.median(x, 1, keepdims=True); return np.array([f.std(1, ddof=1) / f.mean(1), x.std(1, ddof=1), np.median(np.abs(x - md), 1), z.mean(1)])
def go(u, M, ex, seed):
    rng = np.random.default_rng(seed); X = {"linked": [], "same": [], "plain": []}; n_up = {k: np.zeros((2, 4), int) for k in ("same", "plain")}; nt = 0
    for i in np.flatnonzero(u & (M.sum(1) >= 2)):
        l = np.flatnonzero(M[i]); q = np.flatnonzero(OK[i] & ~M[i] & ~ex[i]); n = len(l); nt += 1; ix = {"plain": q[np.argpartition(rng.random((ND, len(q))), n - 1, axis=1)[:, :n]] if n < len(q) else q[rng.integers(0, len(q), (ND, n))]}; pa = []
        for b in range(NB):
            k = int((BIN[i, l] == b).sum()); w = q[BIN[i, q] == b]
            if k: w = w if len(w) else q; pa.append(w[np.argpartition(rng.random((ND, len(w))), k - 1, axis=1)[:, :k]] if k < len(w) else w[rng.integers(0, len(w), (ND, k))])
        ix["same"] = np.concatenate(pa, 1); a = ms(LF[i, l][None], Z[i, l][None])[:, 0]; X["linked"].append((LF[i, l][None], Z[i, l][None]))
        for k, j in ix.items(): x, z = LF[i, j], Z[i, j]; X[k].append((x, z)); v = ms(x, z); n_up[k][0] += a > np.percentile(v, 97.5, axis=1); n_up[k][1] += a < np.percentile(v, 2.5, axis=1)
    C_ = {k: ms(np.concatenate([a for a, _ in v], 1), np.concatenate([b for _, b in v], 1)) for k, v in X.items()}; return nt, sum(a.shape[1] for a, _ in X["linked"]), C_, n_up
rows = []
for j, (g, m, c, u, M, ex) in enumerate(J):
    nt, n, V, up = go(u, M, ex, 20261260 + j)
    for k, nm in enumerate(NM):
        r = dict(TFs=g, model=m, list=c, n_TFs=nt, genes=n, measure=nm, linked=V["linked"][k, 0])
        for w in ("same", "plain"): v = V[w][k]; r.update({w: v.mean(), f"{w}_low": np.percentile(v, 2.5), f"{w}_high": np.percentile(v, 97.5), f"{w}_draws_at_or_above": int((v >= V["linked"][k, 0]).sum()), f"{w}_TFs_above": up[w][0, k], f"{w}_TFs_below": up[w][1, k]})
        rows.append(r)
    print(g, m, c, flush=True)
A = pd.DataFrame(rows); print("@@SPREAD"); print(A.round(4).to_csv(sep="|", index=False)); A.round(5).to_excel(f"{OF}/spread_measures.xlsx", index=False); print("done")
