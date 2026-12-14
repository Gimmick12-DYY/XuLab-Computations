# m76 (SPEC.md): predicted (rows) vs actual (columns) knockdown response, correlation matrices and diagonal tests.
import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m76_stage2_prediction_matrix/out"; NP = 10000
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); NT = len(TFS); OK = F["OK"]; Z = np.nan_to_num(F["Z"]).astype(float); LINK = (F["FA"][:, :, 0] > 0) & OK; NL = LINK.sum(1); ROW = np.flatnonzero(NL > 0); TR = TFS[ROW]; SET = F["tf_set"].astype(str); HO = np.where(SET == "development", F["tf_fold"], 9); assert len(ROW) == 56
D = np.load(f"{O}/pred_dir.npz"); G = np.load(f"{O}/pred_reg.npz"); L = np.load(f"{R}/m72_chromhmm_direction/out/pred_links_z2_ABC_ATAC_CHMM.npz"); ti, gj = np.nonzero(LINK); assert all((q["ti"] == ti).all() and (q["gj"] == gj).all() for q in (D, G, L))
pr = np.where(np.isfinite(L["dev"]), L["dev"], L["test"]); up = D["pred"]; assert np.isfinite(pr).all()
def full(v): A = np.zeros(OK.shape); A[ti, gj] = v; return A
P1 = full(pr * (2 * up - 1)); P3 = full(G["pred"]); S, U = full(pr), full(up); P2 = {}
for fr in (10, 25):
    A = np.zeros(OK.shape)
    for i in ROW: g = np.flatnonzero(LINK[i]); k = g[np.argsort(-S[i, g], kind="stable")][:int(np.ceil(fr / 100 * len(g)))]; A[i, k] = np.where(U[i, k] >= 0.5, 1, -1)
    P2[fr] = A
Z3 = np.sign(Z) * (np.abs(Z) >= 2)
def cc(a, b): return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else np.corrcoef(a, b)[0, 1]
def mat(p, y, gs, rk):
    M = np.full((len(ROW), NT), np.nan)
    for a, i in enumerate(ROW):
        for j in range(NT): g = OK[i] & OK[j] & (LINK[i] if gs == "linked" else True); x, v = p[i, g], y[j, g]; M[a, j] = cc(rankdata(x), rankdata(v)) if rk else cc(x, v)
    return M
def dc(M): return M - np.nanmean(M, 1, keepdims=True) - np.nanmean(M, 0, keepdims=True) + np.nanmean(M)
VER = {}
for gs in ("linked", "all"):
    VER[f"P1_{gs}"] = mat(P1, Z, gs, True); VER[f"P3_{gs}"] = mat(P3, Z, gs, True); VER[f"P2top10_{gs}"] = mat(P2[10], Z3, gs, False); VER[f"P2top25_{gs}"] = mat(P2[25], Z3, gs, False); print(gs, "done", flush=True)
BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]; br = np.isin(TR, BROAD); dv = SET[ROW] == "development"; n = len(ROW); ST, RK, bad = [], [], []
GR = {"all": np.ones(n, bool), "without NRF1": TR != "NRF1", "without RELA": TR != "RELA", "dev": dv, "test": ~dv, "broad 8": br, "other 48": ~br, "all, within held-out set": np.ones(n, bool)}
for v, M in VER.items():
    fin = np.isfinite(M).all(1); bad += [f"{v}: {t}" for t in TR[~fin]]; C = dc(M); rr, rc = {}, {}
    for cn, A in (("raw", M), ("double-centred", C)):
        rr[cn] = np.array([1 + np.sum(A[a] > A[a, ROW[a]]) if fin[a] else np.nan for a in range(n)]); rc[cn] = np.array([1 + np.nansum(A[:, ROW[a]] > A[a, ROW[a]]) if fin[a] else np.nan for a in range(n)])
        RK += [dict(matrix=v, version=cn, TF=TR[a], set=SET[ROW[a]], broad=br[a], linked_genes=int(NL[ROW[a]]), correlation=M[a, ROW[a]], cell=A[a, ROW[a]], row_mean_other_knockdowns=np.nanmean(np.delete(A[a], ROW[a])), rank_in_prediction_row_of_63=rr[cn][a], rank_in_knockdown_column_of_56=rc[cn][a]) for a in range(n)]
    for gn, k in GR.items():
        I = np.flatnonzero(k & fin); m = len(I); Q = M[np.ix_(I, ROW[I])]; rng = np.random.default_rng(20261214); h = HO[ROW[I]]; d0 = np.diag(Q).mean(); pm = np.zeros(NP); ar = np.arange(m); eye = np.eye(m, dtype=bool); same = h[:, None] == h[None]
        for b in range(NP):
            if "within" in gn:
                q = ar.copy()
                for u in np.unique(h): w = np.flatnonzero(h == u); q[w] = rng.permutation(w)
            else: q = rng.permutation(m)
            pm[b] = Q[ar, q].mean()
        offm = ~eye & (same if "within" in gn else True)
        for cn, A in (("raw", M), ("double-centred", C)):
            q = A[np.ix_(I, ROW[I])]; dd = np.diag(q).mean(); r1, r2 = rr[cn][I], rc[cn][I]
            ST.append(dict(matrix=v, version=cn, group=gn, TFs=m, mean_diagonal=dd, median_diagonal=np.median(np.diag(q)), mean_off_diagonal=q[offm].mean(), gap=dd - q[offm].mean(), perm_lo=np.percentile(pm, 2.5) + dd - d0, perm_hi=np.percentile(pm, 97.5) + dd - d0, p_greater=(1 + (pm >= d0 - 1e-12).sum()) / (NP + 1), p_two_sided=(1 + (np.abs(pm - pm.mean()) >= abs(d0 - pm.mean()) - 1e-12).sum()) / (NP + 1), row_first=int((r1 == 1).sum()), row_top5=int((r1 <= 5).sum()), col_first=int((r2 == 1).sum()), col_top5=int((r2 <= 5).sum()), median_row_rank=np.median(r1), median_col_rank=np.median(r2)))
ST, RK = pd.DataFrame(ST), pd.DataFrame(RK); np.savez(f"{O}/matrix.npz", **VER, rows=TR, cols=TFS, row_index=ROW); print("rows left out of the statistics (constant vector):", bad)
notes = pd.DataFrame({"note": ["m76 (SPEC.md). Rows = Stage 2 predicted knockdown response (56 TFs with links), columns = actual Perturb-seq response (63 knockdowns). Every TF is scored by models that did not train on it.", "P1 = P(responder, |z| >= 2) x (2 P(up) - 1); P3 = regression of signed z; both Spearman vs signed z. P2 = called direction of the top 10 % / 25 % of links, Pearson vs the calls at |z| >= 2.", "linked = the row TF's linked genes; all = all tested genes, unlinked = 0. Own genes of both TFs dropped.", "Each matrix sheet: raw block, then double-centred block.", "Permutation: column labels among the shared TFs of the group, 10,000; 'within held-out set' exchanges labels only within the same dev TF fold or the test set.", "Rank 1 = largest correlation.", "Left out of the statistics (constant vector): " + ("; ".join(bad) or "none")]})
with pd.ExcelWriter(f"{O}/stage2_prediction_matrix.xlsx") as w:
    for v, M in VER.items():
        for r0, A, nm in ((0, M, "raw: predicted TF (row) x knockdown TF (column)"), (n + 3, dc(M), "double-centred")): pd.DataFrame(A, TR, TFS).rename_axis(nm).to_excel(w, sheet_name=v, startrow=r0)
    ST.to_excel(w, sheet_name="diagonal_stats", index=False); RK.to_excel(w, sheet_name="per_TF_ranks", index=False); notes.to_excel(w, sheet_name="notes", index=False)
for v in ("P1_linked", "P3_linked"): pd.DataFrame(np.rint(VER[v] * 1000).astype(int), TR, TFS).to_csv(f"{O}/matrix_{v}_x1000.tsv", sep="\t")
pd.set_option("display.width", 330); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40); print(ST.round(4).to_string(index=False)); print("done")
