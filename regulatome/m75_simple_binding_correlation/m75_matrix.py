# m75 amendment 1 (SPEC.md): TF x TF Spearman matrix, binding (rows) vs Perturb-seq knockdown (columns), and diagonal tests.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, shutil
from scipy.stats import rankdata
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m75_simple_binding_correlation/out"
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); C = np.load(f"{O}/binding_counts.npz", allow_pickle=True); TFS = F["tfs"].astype(str); NT = len(TFS); OK = F["OK"]; Z = np.nan_to_num(F["Z"]); X = C["X"].astype(float); ABC = F["FA"][:, :, list(F["abc_names"].astype(str)).index("abc_sum")].astype(float); LK = ((F["FA"][:, :, 0] > 0) & OK).sum(1) > 0; assert list(C["tfs"]) == list(F["tfs"]) and LK.sum() == 56
BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]; isb = np.isin(TFS, BROAD)
def mat(x, y, ix):
    M = np.zeros((len(ix), len(ix)))
    for a, i in enumerate(ix):
        for b, j in enumerate(ix): g = OK[i] & OK[j]; M[a, b] = np.corrcoef(rankdata(x[i, g]), rankdata(y[j, g]))[0, 1]
    return M
dc = lambda M: M - M.mean(1, keepdims=True) - M.mean(0, keepdims=True) + M.mean()
al = np.arange(NT); VER = {}
for b, x, ix in (("10kb", X[:, 1], al), ("1kb", X[:, 0], al), ("50kb", X[:, 2], al), ("abc", ABC, np.flatnonzero(LK))):
    for yn, y in (("signed", Z), ("abs", np.abs(Z))): VER[f"{b}_{yn}"] = (mat(x, y, ix), TFS[ix]); print(b, yn, flush=True)
P = pd.read_excel(f"{O}/simple_binding_correlation.xlsx", sheet_name="per_TF"); q = P[(P.window == "10 kb") & (P.score == "reads") & (P.gene_set == "all genes") & (P.y == "signed z")].set_index("TF").rho.reindex(TFS).values; print("diagonal vs main run, max difference", np.abs(np.diag(VER["10kb_signed"][0]) - q).max()); assert np.allclose(np.diag(VER["10kb_signed"][0]), q)
ST, RK = [], []
for v, (M, t) in VER.items():
    n = len(t); D = dc(M)
    for cn, A in (("raw", M), ("double-centred", D)):
        rr = np.array([rankdata(-A[i], method="min")[i] for i in range(n)]); rc = np.array([rankdata(-A[:, i], method="min")[i] for i in range(n)])
        RK += [dict(version=v, matrix=cn, TF=t[i], rho=M[i, i], cell=A[i, i], n_TFs=n, rank_in_binding_row=int(rr[i]), rank_in_knockdown_column=int(rc[i])) for i in range(n)]
    for gn, k in (("all", np.ones(n, bool)), ("without NRF1", t != "NRF1"), ("broad 8", np.isin(t, BROAD)), ("other TFs", ~np.isin(t, BROAD))):
        S = M[np.ix_(k, k)]; m = len(S); rng = np.random.default_rng(20261214); pm = np.array([S[np.arange(m), rng.permutation(m)].mean() for _ in range(10000)]); d0 = np.diag(S).mean(); p = (1 + np.sum(np.abs(pm - pm.mean()) >= abs(d0 - pm.mean()))) / 10001
        for cn, A in (("raw", S), ("double-centred", dc(S))):
            off = A[~np.eye(m, dtype=bool)].mean(); FU = dc(M) if cn != "raw" else M; I = np.flatnonzero(k); rr = np.array([rankdata(-FU[i], method="min")[i] for i in I]); rc = np.array([rankdata(-FU[:, i], method="min")[i] for i in I]); lo = n + 1
            ST.append(dict(version=v, matrix=cn, group=gn, TFs=m, mean_diagonal=np.diag(A).mean(), mean_off_diagonal=off, gap=np.diag(A).mean() - off, perm_lo=np.percentile(pm, 2.5) - d0 + np.diag(A).mean(), perm_hi=np.percentile(pm, 97.5) - d0 + np.diag(A).mean(), perm_p=p, row_first=int((rr == 1).sum()), row_top5=int((rr <= 5).sum()), col_first=int((rc == 1).sum()), col_top5=int((rc <= 5).sum()), row_last=int((rr == n).sum()), row_bottom5=int((rr >= n - 4).sum()), col_last=int((rc == n).sum()), col_bottom5=int((rc >= n - 4).sum()), median_row_rank=np.median(rr), median_col_rank=np.median(rc)))
ST = pd.DataFrame(ST); RK = pd.DataFrame(RK); np.savez(f"{O}/matrix.npz", **{k: v[0] for k, v in VER.items()}, tfs=TFS, tfs_abc=TFS[LK])
f = f"{O}/simple_binding_correlation.xlsx"; shutil.copy(f, f"{O}/tmp_matrix.xlsx")
with pd.ExcelWriter(f"{O}/tmp_matrix.xlsx", mode="a", engine="openpyxl", if_sheet_exists="replace") as w:
    for s in ("10kb_signed", "10kb_abs", "1kb_signed", "50kb_signed", "abc_signed"):
        M, t = VER[s]
        for r0, A, nm in ((0, M, "raw rho: binding TF (row) x knockdown TF (column)"), (len(t) + 3, dc(M), "double-centred")): pd.DataFrame(A, t, t).rename_axis(nm).to_excel(w, sheet_name=f"matrix_{s}", startrow=r0)
    ST.to_excel(w, sheet_name="diagonal_stats", index=False); RK.to_excel(w, sheet_name="own_cell_ranks", index=False)
shutil.move(f"{O}/tmp_matrix.xlsx", f)
for s in VER: pd.DataFrame(np.rint(VER[s][0] * 1000).astype(int), VER[s][1], VER[s][1]).to_csv(f"{O}/matrix_{s}_x1000.tsv", sep="\t")
pd.set_option("display.width", 330); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40); print(ST.round(4).to_string(index=False)); print("done")
