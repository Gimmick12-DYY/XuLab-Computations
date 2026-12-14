# m77 (SPEC.md): shared loading and diagonal statistics (own cell vs other knockdowns, ranks, label permutation).
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m77_tf_specific_model/out"; NP = 10000
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); UG = F["genes"].astype(str); NT = len(TFS); OK = F["OK"]; Z = np.nan_to_num(F["Z"]).astype(float); SET = F["tf_set"].astype(str); LINK = (F["FA"][:, :, 0] > 0) & OK; ix = {t: i for i, t in enumerate(TFS)}
def spear(a, b):
    if np.ptp(a) == 0 or np.ptp(b) == 0: return np.nan
    return np.corrcoef(rankdata(a), rankdata(b))[0, 1]
def mat(p, y, rows, linked):
    return np.array([[spear(p[i, g], y[j, g]) for j in range(NT) for g in [OK[i] & OK[j] & (LINK[i] if linked else True)]] for i in rows])
def per_tf(M, rows, name):
    out = []
    for a, i in enumerate(rows):
        v = M[a, i]; c = M[:, i]; f = np.isfinite(v); oth = np.delete(M[a], i)
        out.append(dict(matrix=name, TF=TFS[i], set=SET[i], linked_genes=int(LINK[i].sum()), own=v, mean_others=np.nanmean(oth) if f else np.nan, max_others=np.nanmax(oth) if f else np.nan, row_rank=1 + np.nansum(M[a] > v) if f else np.nan, row_rank_from_bottom=1 + np.nansum(M[a] < v) if f else np.nan, col_rank=1 + np.nansum(c > v) if f else np.nan, n_rows=len(rows)))
    return pd.DataFrame(out)
def stats(M, rows, name, groups):
    rows = np.asarray(rows); fin = np.isfinite(M).all(1); P = per_tf(M, rows, name); out = []
    for gn, S in groups.items():
        I = np.flatnonzero(fin & np.isin(rows, list(S))); m = len(I)
        if m < 3: continue
        Q = M[np.ix_(I, rows[I])]; tot = Q.sum(); d0 = np.trace(Q) / m; gap = lambda d: d - (tot - m * d) / (m * (m - 1)); rng = np.random.default_rng(20261214); ar = np.arange(m); pm = np.array([Q[ar, rng.permutation(m)].mean() for _ in range(NP)]); q = P.iloc[I]
        out.append(dict(matrix=name, group=gn, TFs=m, own=d0, others=(tot - m * d0) / (m * (m - 1)), gap=gap(d0), null_lo=gap(np.percentile(pm, 2.5)), null_hi=gap(np.percentile(pm, 97.5)), p_own_larger=(1 + (pm >= d0 - 1e-12).sum()) / (NP + 1), p_two_sided=(1 + (np.abs(pm - pm.mean()) >= abs(d0 - pm.mean()) - 1e-12).sum()) / (NP + 1), row_first=int((q.row_rank == 1).sum()), row_top5=int((q.row_rank <= 5).sum()), row_last=int((q.row_rank_from_bottom == 1).sum()), row_bottom5=int((q.row_rank_from_bottom <= 5).sum()), col_first=int((q.col_rank == 1).sum()), median_row_rank=q.row_rank.median()))
    return out, P
def specific(Zm, okm=OK):
    """(z - median over the other knockdowns) / (1.4826 MAD over the other knockdowns); also z minus that median."""
    X = np.where(okm, Zm, np.nan); S = np.full(X.shape, np.nan); C = S.copy()
    for i in range(len(X)):
        o = np.delete(X, i, 0); med = np.nanmedian(o, 0); mad = 1.4826 * np.nanmedian(np.abs(o - med), 0); mad[mad <= 0] = np.nan; C[i] = X[i] - med; S[i] = C[i] / mad
    return S, C
