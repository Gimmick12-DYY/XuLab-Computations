# m84 (SPEC.md, "Boxes: all genes per knocked-down TF"), step 1, snapatac2 env: fold change of control cells posing as each knockdown (same lanes and cell number), 20 draws.
import os, numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("Z0, F0, C0 = both_(")]; exec(s); P = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True); T8 = list(P["tfs"].astype(str)); OK = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True)["OK"]; tfc = np.array([AL.get(g, g) for g in gt]); rng = np.random.default_rng(20262100); N20 = 20
D = np.zeros((N20, len(T8), len(UG)), np.float32); ZS = np.zeros((N20, len(T8))); n_ = []; mx = 0
for i, t in enumerate(T8):
    ix = np.flatnonzero(tfc == t); n_.append(len(ix)); a, b = cp(ix, CP); mx = max(mx, np.abs(lfc(a, b) - P["lfc"][i])[OK[i]].max()); ng = np.bincount(gem[ix], minlength=nf); n = ng.sum()
    for d in range(N20):
        sm, ref, var, sc, rc = [np.zeros(ng_) for _ in range(5)]
        for gi in np.flatnonzero(ng): m = min(int(ng[gi]), Na[gi] - 1); x = NL[gi][rng.choice(Na[gi], m, replace=False)]; ds = np.asarray(x.sum(0)).ravel(); dc = np.asarray(sp.csr_matrix((np.expm1(x.data), x.indices, x.indptr), shape=x.shape).sum(0)).ravel(); sm += ds * (ng[gi] / m); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m)) * Va[gi]; sc += dc * (ng[gi] / m); rc += ng[gi] * (CP[gi] * Na[gi] - dc) / (Na[gi] - m)
        D[d, i] = lfc((sc / n)[col], (rc / n)[col]); ZS[d, i] = (np.abs(((sm - ref) / n / np.sqrt(var + 1e-6))[col])[OK[i]] >= 2.5).mean()
print("knockdown log2 fold change against the saved one, max difference", mx); assert mx < 1e-2
np.savez_compressed(f"{R}/m84_redo/out/fold_change_distribution/control_fold_changes.npz", tfs=np.array(T8), lfc=D, share_z2p5=ZS, cells=np.array(n_)); print("done")
