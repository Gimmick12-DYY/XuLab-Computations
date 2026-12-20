# m84 (SPEC.md, "Added: why the imputed data link so many genes"), step 1: raw and added calls per bin, ATAC reads per bin, the ATAC control for MACS2.
import os, gzip; import numpy as np, pandas as pd, scipy.sparse as sp; from scipy.io import mmread; from scipy.stats import rankdata; from multiprocessing import Pool
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; UW = f"{X}/unified/work"; O = f"{R}/m84_redo/out/imputed_why"; os.makedirs(O, exist_ok=True)
TFS = [t for t in np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True)["tfs"].astype(str) if os.path.exists(f"{UW}/{t.lower()}/impute/matrix_csr.npz.pre_openmask")]
m_ = open(f"{R}/m46_stage1_imputed/m46_masks.py").read(); ns_ = {}; exec(m_[:m_.index("MAP = chrom_ok")], ns_); MAP = ns_["chrom_ok"] & ~ns_["bl"]; BC, BS = ns_["R"].c.values.astype(str), ns_["R"].s.values.astype(np.int64); OF = {c: np.flatnonzero(BC == c)[0] for c in np.unique(BC)}; NB = {c: int((BC == c).sum()) for c in OF}
def calls(t):
    r = np.diff(mmread(f"{UW}/{t.lower()}/mm/matrix.mtx.gz").tocsr().indptr).astype(np.int32); m = np.diff(sp.load_npz(f"{UW}/{t.lower()}/impute/matrix_csr.npz.pre_openmask").tocsr().indptr).astype(np.int32); assert len(r) == len(m) == len(BC); return r, m
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 8))) as p: Z = p.map(calls, TFS, chunksize=1)
    raw, imp = np.array([z[0] for z in Z]), np.array([z[1] for z in Z]); add = imp - raw; assert add.min() >= 0, "raw calls are not all kept"
    P = pd.read_csv(f"{X}/data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2]); op = np.zeros(len(BC), bool)
    for c, s, e in P.values:
        if c in OF: op[OF[c] + s // 1000:OF[c] + min((e - 1) // 1000, NB[c] - 1) + 1] = True
    at = np.zeros(len(BC), np.int64)
    for A in pd.read_csv(f"{R}/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], chunksize=20_000_000):
        pos = np.where(A[5].values == "+", A[1].values, A[2].values - 1); b = A[0].map(OF); n = A[0].map(NB); k = b.notna().values & (pos // 1000 < n.fillna(0).values); at += np.bincount(b.values[k].astype(int) + pos[k] // 1000, minlength=len(at))
    N = min(int(1.2 * imp.sum(1).max()), int(at.sum())); ct = np.random.default_rng(20400000).multivariate_hypergeometric(at, N, method="marginals")
    with open(f"{O}/atac_control.bed", "w") as h:
        for i in np.flatnonzero(ct): h.write(f"{BC[i]}\t{BS[i] + 500}\t{BS[i] + 502}\n" * ct[i])
    np.savez_compressed(f"{O}/bins.npz", tfs=np.array(TFS), raw=raw.astype(np.uint16), imp=imp.astype(np.uint16), atac=at, control=ct, open=op, map=MAP)
    assert imp.max() < 65536; print(f"@@ATAC ends {at.sum()}, in the control {N}, largest imputed TF {imp.sum(1).max()}, bins that touch an ATAC peak {(op & MAP).sum()} of {MAP.sum()} = {100 * (op & MAP).sum() / MAP.sum():.1f} %, ATAC ends in them {100 * at[op].sum() / at.sum():.1f} %", flush=True)
    k = op & MAP; rk = lambda M: (lambda q: (q - q.mean(1, keepdims=True)) / q.std(1, keepdims=True))(np.array([rankdata(x) for x in M], np.float32)); Ra, Rr, A_ = rk(add[:, k]), rk(raw[:, k]), rk(at[None, k]); n = k.sum(); sa, sr = Ra @ A_[0] / n, Rr @ A_[0] / n; own = (Ra * Rr).sum(1) / n; CA, CR = Ra @ Ra.T / n, Rr @ Rr.T / n; u = np.triu_indices(len(TFS), 1); oth = (Ra @ Rr.T / n); np.fill_diagonal(oth, np.nan)
    D = pd.DataFrame(dict(TF=TFS, raw_calls=raw.sum(1), added_calls=add.sum(1), imputed_over_raw=imp.sum(1) / raw.sum(1), raw_in_ATAC_pct=100 * raw[:, op].sum(1) / raw.sum(1), added_in_ATAC_pct=100 * add[:, op].sum(1) / np.maximum(add.sum(1), 1), raw_vs_ATAC=sr, added_vs_ATAC=sa, added_vs_own_raw=own, added_vs_raw_of_other_TFs=np.nanmean(oth, 1), control_ratio_6b=imp[:, k].sum(1) / ct[k].sum(), control_ratio_6a=imp.sum(1) / ct.sum())); D.to_csv(f"{O}/calls_per_TF.tsv", sep="\t", index=False)
    print("@@CALLS"); print(D.round(3).to_csv(sep="|", index=False)); print("@@MEDIAN", D.median(numeric_only=True).round(3).to_dict()); print(f"@@BETWEEN TFs, median Spearman in the ATAC bins: raw {np.median(CR[u]):.3f}, added {np.median(CA[u]):.3f}; own raw closest to own added in {(own > np.nanmax(oth, 1)).sum()} of {len(TFS)} TFs; done")
