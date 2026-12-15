# m85 (SPEC.md) step 3, A1: reproducible targets. m78 reading and z (all cells); 20 random half splits per knockdown unit; a target in a split = |z| >= 2 in both halves, same sign.
import os
R = "/work/users/d/y/dyy12/XuLab/regulatome"; _s = open(f"{R}/m78_cell_selection_check/m78_stream.py").read(); exec(_s[:_s.index("# selections")])  # cells, control means / variances (whole and the 20 control half splits), z_
O = f"{R}/m85_weak_signal/out"; os.makedirs(O, exist_ok=True)
gt = S.gene_target.values.astype(str); gp = S.guide_target.values.astype(str)
def units(m):
    U = {}
    for g in tars:
        ix = np.flatnonzero((gt == g) & m); parts = [ix[gp[ix] == p] for p in sorted(set(gp[gt == g]))] if g in dual else [ix]
        for c, q in enumerate(parts):
            if len(q) >= MINC: U[(g, c)] = q
    return U
own = np.zeros((79, len(UG)), bool)
for i, t in enumerate(P79): own[i] = np.isin(UG, [g for g in tars if AL.get(g, g) == t] + [t])
def tfmat(D):
    M = np.full((79, len(UG)), np.nan)
    for i, t in enumerate(P79):
        v = [np.mean([D[k] for k in D if k[0] == g], 0) for g in sorted({k[0] for k in D if AL.get(k[0], k[0]) == t})]
        if v: M[i] = np.mean(v, 0)
    M[own] = np.nan; return M
U = units(np.ones(len(S), bool)); ZA = tfmat({k: z_(ix, Ma, Va, Na) for k, ix in U.items()})
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); assert (M8["genes"].astype(str) == np.array(UG).astype(str)).all(); ix = [P79.index(t) for t in T8]; d = np.abs(ZA[ix] - M8["Z"])[M8["OK"]]; print("all-cell z against m82: max difference", np.nanmax(d), "median", np.nanmedian(d), flush=True)
REP = np.zeros((79, len(UG)), np.int16); OPP = np.zeros((79, len(UG)), np.int16); ONE = np.zeros((79, len(UG)), np.int16); rng = np.random.default_rng(20261216)
for s in range(NS):
    D = [{}, {}]
    for k, q in U.items():
        p = rng.permutation(q); h = len(p) // 2
        for j, part in enumerate((p[:h], p[h:])): D[j][k] = z_(part, Mh[j, s], Vh[j, s], Nh[j])
    A, B = [np.nan_to_num(tfmat(x)) for x in D]; REP += ((A >= 2) & (B >= 2)) | ((A <= -2) & (B <= -2)); OPP += ((A >= 2) & (B <= -2)) | ((A <= -2) & (B >= 2)); ONE += (np.abs(A) >= 2).astype(np.int16) + (np.abs(B) >= 2); print("split", s, flush=True)
np.savez_compressed(f"{O}/halves.npz", tfs=np.array(P79), genes=np.array(UG), rep=REP, opp=OPP, one_half=ONE, splits=NS, z_all=ZA.astype(np.float32)); print("done")
