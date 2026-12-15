# m84 (SPEC.md, "P values from control cells"), step 1, snapatac2 env. Array task k: 25 draws of control cells with each TF's cell numbers and lanes, z as in the benchmark. Task 0 also: z per guide pair and the cell-level rank-sum test.
import os, sys, numpy as np
R = "/work/users/d/y/dyy12/XuLab/regulatome"; task = int(sys.argv[1]); NR = 25; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("Z0, F0, C0 = both_(")]; exec(s)
O = f"{R}/m84_redo/out/p_values"; os.makedirs(O, exist_ok=True); M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); ti = [P79.index(t) for t in T8]; OK = M8["OK"]; AZ = np.abs(M8["Z"]); D = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); m = D["control"].mean(0); eb = np.minimum((np.argsort(np.argsort(np.nan_to_num(m))) * 10) // len(m), 9)
UP, tfc = U, np.array([AL.get(g, g) for g in gt]); mu = M8["pooled_tfs"].astype(str); U = {k: v for k, v in U.items() if AL.get(k[0], k[0]) not in mu}; U.update({(min(g for g in tars if AL.get(g, g) == t), 0): np.flatnonzero(tfc == t) for t in mu})  # one unit per TF, cells of all guide pairs
ZU = {k: z_(ix, Ma, Va, Na) for k, ix in U.items()}; print("z against the pooled matrix, max difference", np.abs(np.abs(tfmat(ZU)[ti]) - AZ)[OK].max(), flush=True)
if task == 0:
    np.savez_compressed(f"{O}/guide_z.npz", units=np.array([f"{AL.get(g, g)}|{g}|{c}" for g, c in UP]), cells=np.array([len(x) for x in UP.values()]), z=np.array([z_(ix, Ma, Va, Na) for ix in UP.values()]).astype(np.float32), genes=np.array(UG).astype(str))
    A = sp.vstack(NL).tocsr()[:, col].tocsc(); X = L[:, col].tocsc(); nc = A.shape[0]; tc = {t: np.concatenate([ix for (g, c), ix in U.items() if AL.get(g, g) == t]) for t in T8}; rg = np.random.default_rng(7); lo = np.r_[0, np.cumsum(Na)]; fk = {}
    for t, ix in tc.items(): ng = np.bincount(gem[ix], minlength=nf); fk[t] = np.concatenate([lo[gi] + rg.choice(Na[gi], min(ng[gi], Na[gi]), replace=False) for gi in np.flatnonzero(ng)])
    W = {n: np.zeros((len(T8), len(col)), np.float32) for n in ("real", "control")}
    for j in range(len(col)):
        v = np.sort(A.data[A.indptr[j]:A.indptr[j + 1]]); n0 = nc - len(v)
        for n, Q, sets in (("real", X, tc), ("control", A, fk)):
            y = np.zeros(Q.shape[0]); r = Q.indices[Q.indptr[j]:Q.indptr[j + 1]]; d = Q.data[Q.indptr[j]:Q.indptr[j + 1]]; y[:] = n0 / 2; y[r] = n0 + (np.searchsorted(v, d, "left") + np.searchsorted(v, d, "right")) / 2; nz = np.zeros(Q.shape[0], bool); nz[r] = True
            for i, t in enumerate(T8): q = sets[t]; k = len(q); N = nc + k; z0 = n0 + k - nz[q].sum(); W[n][i, j] = (y[q].sum() - nc * k / 2) / np.sqrt(nc * k / 12 * ((N + 1) - (z0 ** 3 - z0) / (N * (N - 1.0))) + 1e-9)
    np.savez_compressed(f"{O}/rank_sum.npz", tfs=np.array(T8), genes=np.array(UG).astype(str), z=W["real"], z_control=W["control"]); print("rank sum done", flush=True)
rng = np.random.default_rng(20261218 + 1000 * task); HB = np.arange(0, 12.0001, .02); GE = np.zeros(OK.shape, np.int32); HH = np.zeros((len(T8), 10, len(HB)), np.int64); SQ = np.zeros(OK.shape); bad = np.zeros(OK.shape, int)
for d in range(NR):
    Zc = {}
    for k, ix in U.items():
        ng = np.bincount(gem[ix], minlength=nf); n = ng.sum(); sm, ref, var = [np.zeros(ng_) for _ in range(3)]
        for gi in np.flatnonzero(ng): m_ = min(int(ng[gi]), Na[gi] - 1); ds = np.asarray(NL[gi][rng.choice(Na[gi], m_, replace=False)].sum(0)).ravel(); sm += ds * (ng[gi] / m_); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m_); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m_)) * Va[gi]
        Zc[k] = ((sm - ref) / n / np.sqrt(var + 1e-6))[col]
    a = np.abs(tfmat(Zc)[ti]); a[~OK] = -1; GE += a >= AZ; SQ += np.where(OK, a, 0) ** 2
    for i in range(len(T8)): g = OK[i]; np.add.at(HH[i], (eb[g], np.minimum((a[i, g] / .02).astype(int), len(HB) - 1)), 1)
    if d % 5 == 0: print("draw", d, flush=True)
np.savez_compressed(f"{O}/draws_{task:02d}.npz", tfs=np.array(T8), n=NR, ge=GE, hist=HH, sq=SQ, expression_bin=eb); print("done")
