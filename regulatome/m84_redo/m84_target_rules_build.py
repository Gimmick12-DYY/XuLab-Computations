# m84 (SPEC.md, "Stricter target rules"), step 1, snapatac2 env: z and fold change per TF, the same for 10 draws of control cells, and how often a target repeats in both cell halves, per target rule. Reading and z of m78_stream.py.
import os
R = "/work/users/d/y/dyy12/XuLab/regulatome"; _s = open(f"{R}/m78_cell_selection_check/m78_stream.py").read(); _s = _s[:_s.index("# selections")]
def rep_(a, b):
    global _s
    assert _s.count(a) == 1, a; _s = _s.replace(a, b)
rep_("blocks, obs, NL = [], [], []", "blocks, obs, NL = [], [], []; Ch = np.zeros((2, NS, nf, ng_), np.float32)")  # control CP10k of the two control halves
rep_("    blocks.append(L[keep]);", "    q_ = C10[ntc].tocsr(); c1 = (q_.T @ I.T).T.astype(float); cs = np.asarray(q_.sum(0)).ravel().astype(float); Ch[0, :, gi] = c1 / h; Ch[1, :, gi] = (cs - c1) / (n - h)\n    blocks.append(L[keep]);"); exec(_s)
O = f"{R}/m84_redo/out/target_rules"; os.makedirs(O, exist_ok=True); gt = S.gene_target.values.astype(str); gp = S.guide_target.values.astype(str); own = np.zeros((79, len(UG)), bool)
for i, t in enumerate(P79): own[i] = np.isin(UG, [g for g in tars if AL.get(g, g) == t] + [t])
U = {}
for g in tars:
    ix = np.flatnonzero(gt == g); parts = [ix[gp[ix] == p] for p in sorted(set(gp[gt == g]))] if g in dual else [ix]
    for c, q in enumerate(parts):
        if len(q) >= MINC: U[(g, c)] = q
def tfmat(D):
    M = np.full((79, len(UG)), np.nan)
    for i, t in enumerate(P79):
        v = [np.mean([D[k] for k in D if k[0] == g], 0) for g in sorted({k[0] for k in D if AL.get(k[0], k[0]) == t})]
        if v: M[i] = np.mean(v, 0)
    M[own] = np.nan; return M
def cp(ix, C): q = L[ix]; q = sp.csr_matrix((np.expm1(q.data), q.indices, q.indptr), shape=q.shape); w = np.bincount(gem[ix], minlength=nf).astype(float); return np.asarray(q.mean(0)).ravel()[col], ((w[:, None] * C).sum(0) / w.sum())[col]
lfc = lambda a, b: np.log2((a + .1) / (b + .1))
def both_(get, f):  # z and log2 fold change per TF
    Z, A, B = {}, {}, {}
    for k, ix in get.items(): Z[k], (A[k], B[k]) = f(k, ix)
    a, b = tfmat(A), tfmat(B); return tfmat(Z).astype(np.float32), lfc(a, b).astype(np.float32), b
Z0, F0, C0 = both_(U, lambda k, ix: (z_(ix, Ma, Va, Na), cp(ix, CP))); M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); E = np.load(f"{R}/m83_cv_before_after/out/means_all_cells.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); ti = [P79.index(t) for t in T8]; OK = M8["OK"]
print("z against m82, max difference", np.abs(Z0[ti] - M8["Z"])[OK].max(), "fold change against m83", np.abs(F0[ti] - lfc(E["kd"], E["control"]))[OK].max(), flush=True)
RULES = {"|z| >= 2 (now)": ("z", 2), "|z| >= 2.5": ("z", 2.5), "|z| >= 3": ("z", 3), "|z| >= 4": ("z", 4), "|z| >= 5": ("z", 5), "1.25x": ("f", .3219), "1.5x": ("f", .585), "2x": ("f", 1), "2.83x (|log2FC| >= 1.5)": ("f", 1.5), "|z| >= 2 and 1.5x": ("zf", .585), "|z| >= 2 and 2.83x": ("zf", 1.5), "top 100 by |z|": ("top", 100), "top 200 by |z|": ("top", 200), "top 500 by |z|": ("top", 500)}
def call(Z, F, r):
    k, c = RULES[r]; z, f = np.where(OK, np.abs(np.nan_to_num(Z)), -1), np.where(OK, np.abs(np.nan_to_num(F)), -1)
    if k == "top": o = np.argsort(-z, axis=1, kind="stable")[:, :c]; m = np.zeros(OK.shape, bool); np.put_along_axis(m, o, True, 1); return m & OK
    return z >= c if k == "z" else f >= c - 1e-4 if k == "f" else (z >= 2) & (f >= c - 1e-4)
T = {r: call(Z0[ti], F0[ti], r) for r in RULES}; CH = {r: np.zeros((ND, len(ti)), int) for r in RULES}
for d in range(ND):
    def draw(k, ix):
        ng = np.bincount(gem[ix], minlength=nf); n = ng.sum(); sm, ref, var, sc, rc = [np.zeros(ng_) for _ in range(5)]
        for gi in np.flatnonzero(ng): m = min(int(ng[gi]), Na[gi] - 1); x = NL[gi][rng.choice(Na[gi], m, replace=False)]; ds = np.asarray(x.sum(0)).ravel(); dc = np.asarray(sp.csr_matrix((np.expm1(x.data), x.indices, x.indptr), shape=x.shape).sum(0)).ravel(); sm += ds * (ng[gi] / m); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m)) * Va[gi]; sc += dc * (ng[gi] / m); rc += ng[gi] * (CP[gi] * Na[gi] - dc) / (Na[gi] - m)
        return ((sm - ref) / n / np.sqrt(var + 1e-6))[col], ((sc / n)[col], (rc / n)[col])
    z, f, _ = both_(U, draw)
    for r in RULES: CH[r][d] = call(z[ti], f[ti], r).sum(1)
    print("control draw", d, flush=True)
RP = {r: np.zeros(OK.shape, np.int16) for r in RULES}; rng = np.random.default_rng(20261216)
for s in range(NS):
    H = [{}, {}]
    for k, q in U.items(): p = rng.permutation(q); h = len(p) // 2; H[0][k], H[1][k] = p[:h], p[h:]
    X_ = [both_(H[j], lambda k, ix, j=j: (z_(ix, Mh[j, s], Vh[j, s], Nh[j]), cp(ix, Ch[j, s])))[:2] for j in (0, 1)]
    for r in RULES: a, b = [call(x[0][ti], x[1][ti], r) for x in X_]; v = 1 if RULES[r][0] == "f" else 0; RP[r] += a & b & (np.sign(np.nan_to_num(X_[0][v][ti])) == np.sign(np.nan_to_num(X_[1][v][ti])))
    print("split", s, flush=True)
old = np.load(f"{R}/m85_weak_signal/out/halves.npz", allow_pickle=True); print("repeats at |z| >= 2 in half the splits, here and m85:", int((RP["|z| >= 2 (now)"] >= 10).sum()), int((OK & (old["rep"][[list(old["tfs"].astype(str)).index(t) for t in T8]] >= 10)).sum()))
np.savez_compressed(f"{O}/target_rules.npz", tfs=np.array(T8), rules=np.array(list(RULES)), Z=Z0[ti], lfc=F0[ti], control=C0[ti], T=np.array([T[r] for r in RULES]), chance=np.array([CH[r] for r in RULES]), repeats=np.array([RP[r] for r in RULES]), splits=NS); print("done")
