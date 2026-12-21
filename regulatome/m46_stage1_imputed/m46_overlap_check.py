# m46 check: raw vs imputed agreement at EQUAL size (the 9% figure compared 26,532 lab-summit bins with only ~4,753 imputed >= 1% bins).
# Per TF, within the 104,738 ATAC bins: lab top-5,000 summit bins vs the same number of top imputed bins (pseudobulk) and top raw bins (raw pseudobulk = raw cell x bin calls);
# also Spearman of raw vs imputed pseudobulk per bin, own TF vs the mean over other TFs (the diagonal).
import os
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
from scipy.stats import spearmanr
X = "/work/users/d/y/dyy12/XuLab"; U = f"{X}/unified/work"; V = "/vast/som/xujie_lab/TAGATG-293T/bigwig"; O = f"{X}/regulatome/m46_stage1_imputed/out"
reg = [l.strip() for l in open(f"{U}/nfya/impute/regions.tsv")]; R = pd.DataFrame({"c": [r.split(":")[0] for r in reg], "s": [int(r.split(":")[1].split("-")[0]) for r in reg]})
mi = np.load(f"{X}/complex_screen/motif_shared_20261103/fg/signal_mask.npz", allow_pickle=True)["bins"]; pos = np.full(len(R), -1); pos[mi] = np.arange(len(mi))
OFF = {c: (g.index.values[0], g.s.values[0], len(g)) for c, g in R.groupby("c", sort=False)}
def bidx(c, p):
    out = np.full(len(p), -1)
    for ch in np.unique(c):
        if ch not in OFF: continue
        i0, s0, n = OFF[ch]; mm = c == ch; k = (p[mm] - s0) // 1000; ok = (k >= 0) & (k < n); r = np.full(mm.sum(), -1); r[ok] = i0 + k[ok]; out[mm] = r
    return out
TFS = [l.strip() for l in open(f"{X}/regulatome/m46_stage1_imputed/tfs63.txt") if l.strip()]; IMP, RAW, rows = {}, {}, []
for t in TFS:
    tl = t.lower(); x = sp.load_npz(f"{U}/{tl}/impute/matrix_csr.npz"); IMP[t] = np.asarray(x.sum(1)).ravel()[mi].astype(float); del x
    rm = f"{U}/{tl}/mm/matrix.mtx.gz"; r = sio.mmread(rm).tocsr(); r.data[:] = 1; RAW[t] = np.asarray(r.sum(1)).ravel()[mi].astype(float) if r.shape[0] == len(R) else np.asarray(r.sum(0)).ravel()[mi].astype(float); del r
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 6, 9], names=["c", "s", "sig", "off"]).sort_values("sig", ascending=False)
    b = pos[np.maximum(bidx(P.c.values.astype(str), (P.s + P.off).values), 0)]; b = b[b >= 0]; _, first = np.unique(b, return_index=True); lab = b[np.sort(first)][:5000]; n = len(lab)
    top = lambda v: np.argsort(-v, kind="stable")[:n]; ti_, tr_ = top(IMP[t]), top(RAW[t]); rnd = np.random.default_rng(1).choice(len(mi), n, replace=False)
    rows.append({"TF": t, "lab top summit bins (in ATAC bins)": n, "share also in top-n imputed bins": len(np.intersect1d(lab, ti_)) / n, "share also in top-n raw bins": len(np.intersect1d(lab, tr_)) / n,
                 "top-n imputed vs top-n raw bins, share shared": len(np.intersect1d(ti_, tr_)) / n, "random n bins (reference)": len(np.intersect1d(lab, rnd)) / n,
                 "Spearman raw vs imputed pseudobulk (all ATAC bins)": spearmanr(RAW[t], IMP[t]).correlation})
D = pd.DataFrame(rows)
mean_other = lambda d, t: np.mean([d[u] for u in TFS if u != t], 0)
D["Spearman imputed vs mean of other TFs' imputed"] = [spearmanr(IMP[t], mean_other(IMP, t)).correlation for t in TFS]
D["Spearman raw vs mean of other TFs' raw"] = [spearmanr(RAW[t], mean_other(RAW, t)).correlation for t in TFS]
D.to_csv(f"{O}/5b_raw_vs_imputed_equal_size.tsv", sep="\t", index=False, float_format="%.4g")
print(D.describe().T[["50%", "min", "max"]].round(3).to_string()); print(D[D.TF.isin(["NRF1", "E4F1", "CTCF", "NFYA", "ZNF777", "MAZ", "ZNF503"])].round(3).to_string(index=False))
# diagonal: raw TF i vs imputed TF j, Spearman over bins, 63 x 63 summary
C = np.array([[spearmanr(RAW[a], IMP[b]).correlation for b in TFS] for a in TFS]); off = ~np.eye(len(TFS), dtype=bool)
print("raw-vs-imputed matrix: diagonal median", round(np.median(np.diag(C)), 3), "off-diagonal median", round(np.median(C[off]), 3), "own imputed is best match for raw TF in", int((C.argmax(1) == np.arange(len(TFS))).sum()), "of", len(TFS))
pd.DataFrame(C, index=TFS, columns=TFS).to_csv(f"{O}/5c_raw_vs_imputed_spearman_matrix.tsv", sep="\t", float_format="%.4g"); print("done")
