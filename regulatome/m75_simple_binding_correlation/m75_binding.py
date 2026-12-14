# m75 (SPEC.md): 5-prime ends near each TSS per TF (1 / 10 / 50 kb), the same for OmniATAC, and 20 random cell splits.
import os, gzip
import numpy as np, pandas as pd, scipy.sparse as sp
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m75_simple_binding_correlation/out"; FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; NB = f"{R}/m2c_abc_canonical/results/HEK293T_hicfixed"; ATAC = f"{R}/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz"; W = [1000, 10000, 50000]; NS = 20
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); UG = F["genes"].astype(str); NG = len(UG)
GL = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss"]).drop_duplicates("name", keep="last").set_index("name").reindex(UG); assert GL.tss.notna().all(); CH = GL.chr.values.astype(str); TS = GL.tss.values.astype(np.int64)
def load(f, cell):
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 3, 5] if cell else [0, 1, 2, 5], names=["c", "s", "e", "b", "q", "st"], dtype={"c": "category", "st": "category", "b": "category"}); p = np.where(D.st.values == "+", D.s.values, D.e.values - 1); return D.c.astype(str).values, p, (D.b.cat.codes.values if cell else None)
def total(c, p):  # reads with |p - tss| <= w
    M = np.zeros((len(W), NG), np.int64)
    for ch in np.unique(CH):
        x = np.sort(p[c == ch]); g = np.flatnonzero(CH == ch)
        for k, w in enumerate(W): M[k, g] = np.searchsorted(x, TS[g] + w, "right") - np.searchsorted(x, TS[g] - w, "left")
    return M
def one(i):
    c, p, b = load(f"{FR}/TF.{TFS[i]}.bed.gz", True); M = total(c, p); nc = b.max() + 1; rng = np.random.default_rng(20261214 + i); I = np.zeros((NS, nc), bool)
    for s in range(NS): I[s, rng.permutation(nc)[:nc // 2]] = True
    H1 = np.zeros((NS, len(W), NG), np.int32)
    for s in range(NS): k = I[s, b]; H1[s] = total(c[k], p[k])
    return M, H1, len(p), nc
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as P: RES = P.map(one, range(len(TFS)), chunksize=1)
    c, p, _ = load(ATAC, False); AT = total(c, p); print("ATAC ends", len(p), flush=True)
    X = np.stack([r[0] for r in RES]); H1 = np.stack([r[1] for r in RES]); N = np.array([r[2] for r in RES]); NC = np.array([r[3] for r in RES])
    np.savez_compressed(f"{O}/binding_counts.npz", X=X, H1=H1, reads=N, cells=NC, ATAC=AT, atac_reads=len(p), tfs=TFS, genes=UG, windows=np.array(W))
    for k, w in enumerate(W): print(w, "genes with >= 1 read, median over TFs", np.median((X[:, k] > 0).sum(1)), "median reads", np.median(X[:, k].sum(1)))
    print("done")
