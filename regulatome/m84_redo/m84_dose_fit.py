# m84 (SPEC.md, "Boxes with sgRNA dose"), step 1, snapatac2 env: Poisson regression of every gene on knockdown, sgRNA dose and their product; own-gene check; the same for control cells posing as each knockdown. Reading of m78_controls.py.
import os, numpy as np, pandas as pd
from scipy.stats import spearmanr, norm
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m78_cell_selection_check/m78_controls.py").read(); s = s[:s.index("npct = NC.groupby")]; a = "N2 = N_.multiply(N_).tocsr(); CPN = N_.copy(); CPN.data = np.expm1(CPN.data); "; assert s.count(a) == 1; exec(s.replace(a, ""))
O = f"{R}/m84_redo/out/sgrna_dose"; os.makedirs(O, exist_ok=True); M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); OK = M8["OK"]; assert (M8["genes"].astype(str) == UG).all(); ND_ = 20; rng = np.random.default_rng(20262200)
def counts(X, tot): X = X.tocsr(copy=True); r = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr)); v = np.expm1(X.data.astype(np.float64)) * tot[r] / 1e4; w = np.rint(v); e = np.abs(v - w).max(); X.data = w.astype(np.float32); return X, e
own_c = {g: (np.expm1(L[:, j].toarray().ravel().astype(float)), np.expm1(N_[:, j].toarray().ravel().astype(float))) for g, j in ow.items()}
Y, e1 = counts(L[:, col], C.total.values); del L; YN, e2 = counts(N_[:, col], NC.total.values); del N_; print("counts are whole numbers, largest rounding", e1, e2, flush=True)
raw = lambda D: np.log((D.sg.values + 1) / D.total.values); dN, dC, gN, gC, tN, tC = raw(NC), raw(C), NC.gem.values, C.gem.values, NC.total.values, C.total.values; md = np.array([np.median(dN[gN == g]) for g in range(nf)]); print("lanes", nf, "median control dose per lane before centring", md.min(), md.max(), "overall", np.median(dN)); dN -= md[gN]; dC -= md[gC]
q3 = lambda v: np.round(np.percentile(v, (10, 50, 90)), 3); print("dose of the control cells, 10 50 90 %", q3(dN), "knockdown cells", q3(dC), "range", dN.min(), dN.max(), dC.min(), dC.max(), flush=True)
B = np.linspace(-10, 10, 1001); G_ = len(UG)
def Hs(T, d, g):  # per lane: sums of T d^k exp(b d) on the slope grid, k = 0, 1, 2
    o = np.zeros((3, nf, len(B)))
    for i in range(0, len(T), 4000): z = slice(i, i + 4000); E = T[z, None] * np.exp(d[z, None] * B); W = sp.csr_matrix((np.ones(len(E)), (g[z], np.arange(len(E)))), shape=(nf, len(E))); x = d[z, None]; o += np.stack([W @ E, W @ (E * x), W @ (E * x * x)])
    return o
def Ss(X, d, g): W = sp.csr_matrix((np.ones(len(d)), (g, np.arange(len(d)))), shape=(nf, len(d))); return np.stack([(W @ X).toarray(), (W @ sp.diags(d) @ X).toarray()]).astype(float)  # per lane: sums of the counts and of counts x dose
def fit(S0, S1, H):  # maximum likelihood of log mean = log T + b0 + b1 d for all genes: H1/H0 at b1 equals S1/S0
    ok = S0 > 0; b1 = np.zeros(len(S0)); b1[ok] = np.interp(S1[ok] / S0[ok], H[1] / H[0], B); lh = np.interp(b1, B, np.log(H[0])); b0 = np.full(len(S0), -np.inf); b0[ok] = np.log(S0[ok]) - lh[ok]; return b0, b1
at = lambda H, b0, b1: [np.exp(b0 + np.interp(b1, B, np.log(H[0]))), *(np.exp(b0 + np.interp(b1, B, np.log(H[0]))) * np.interp(b1, B, H[k] / H[0]) for k in (1, 2))]  # fitted totals of mean x d^k
def pear(X, T, d, b0, b1, S0):  # Pearson chi2 per gene
    X = X.tocsr(); r = np.repeat(np.arange(X.shape[0]), np.diff(X.indptr)); v = X.data.astype(float); j = X.indices; return np.bincount(j, v * v / T[r] * np.exp(-b0[j] - b1[j] * d[r]), G_) - S0
HN, SN = Hs(tN, dN, gN), Ss(YN, dN, gN); NN = np.bincount(gN, minlength=nf); b0, b1 = fit(*SN.sum(1), HN.sum(1)); X2 = np.zeros(G_)
for i in range(0, len(tN), 10000): z = slice(i, i + 10000); X2 += pear(YN[z], tN[z], dN[z], b0, b1, np.asarray(YN[z].sum(0)).ravel().astype(float))
print("control cells: dispersion, 5 50 95 %", np.percentile(X2 / (len(tN) - 2), (5, 50, 95)), "slope on dose, 5 50 95 %", np.percentile(b1, (5, 50, 95)), flush=True)
def model(X, T, d, g, HN_, SN_, NN_):  # one knockdown (or fake one) against the controls of the same lanes, each lane weighted as in the knockdown
    n = np.bincount(g, minlength=nf).astype(float); w = np.where(n > 0, n / np.maximum(NN_, 1), 0); Hk, Sk = Hs(T, d, g).sum(1), Ss(X, d, g).sum(1); k0, k1 = fit(*Sk, Hk); Hc, Hc2 = np.tensordot(w, HN_, (0, 1)), np.tensordot(w ** 2, HN_, (0, 1)); c0, c1 = fit(*np.tensordot(w, SN_, (0, 1)), Hc)
    with np.errstate(all="ignore"):
        phi = (X2 + np.where(Sk[0] > 0, pear(X, T, d, np.where(Sk[0] > 0, k0, 0), k1, Sk[0]), 0)) / (len(tN) + len(T) - 4); m = at(Hk, k0, k1); vk = 1 / (m[2] - m[1] ** 2 / m[0]); A, V = at(Hc, c0, c1), at(Hc2, c0, c1); D = A[0] * A[2] - A[1] ** 2; vc = (A[1] ** 2 * V[0] - 2 * A[0] * A[1] * V[1] + A[0] ** 2 * V[2]) / D ** 2; zz = (k1 - c1) / np.sqrt(phi * (vk + vc))
    d9 = np.percentile(d, 90); f = lambda x0, x1, u: 1e4 * np.exp(x0 + x1 * u) + .1; return np.log2(f(k0, k1, d9) / f(c0, c1, d9)), np.where(np.isfinite(zz), zz, 0), k1, c1, d9, int((np.abs(k1) > 9.99).sum()), int((Sk[0] == 0).sum())
gt = S.gene_target.values.astype(str); tfc = np.array([AL.get(g, g) for g in gt]); IX = [np.flatnonzero(tfc == t) for t in T8]
# own-gene check
rows = []
for t, ix in zip(T8, IX):
    gs_ = [g for g in sorted(set(gt[ix])) if g in ow]; r = dict(TF=t, cells=len(ix), d10=q3(dC[ix])[0], d50=q3(dC[ix])[1], d90=q3(dC[ix])[2])
    if gs_:
        rel, rate = np.zeros(len(ix)), np.zeros(len(ix)); k = np.isin(gt[ix], gs_)
        for g in gs_: m = gt[ix] == g; w = np.bincount(gC[ix[m]], minlength=nf); mu = sum(w[q] * own_c[g][1][gN == q].mean() for q in np.flatnonzero(w)) / w.sum(); rel[m] = own_c[g][0][ix[m]] / mu; rate[m] = mu
        i = ix[k]; d, x, off = dC[i], rel[k], tC[i] / 1e4 * rate[k]; y = np.rint(x * off); th = np.argsort(np.argsort(d)) * 3 // len(d); b = np.zeros(2); b[0] = np.log(max(y.sum(), .5) / off.sum()); Xd = np.c_[np.ones(len(d)), d]
        for _ in range(100): mu = off * np.exp(Xd @ b); st = np.linalg.solve((Xd * mu[:, None]).T @ Xd + 1e-9 * np.eye(2), Xd.T @ (y - mu)); b += np.clip(st, -1, 1)
        ph = max(((y - mu) ** 2 / mu).sum() / (len(y) - 2), 1); se = np.sqrt(ph * np.linalg.inv((Xd * mu[:, None]).T @ Xd)[1, 1]); cs = []
        for g in gs_: yc = own_c[g][1]; u, v = np.array([(yc * tN).sum()]), np.array([(yc * tN * dN).sum()]); cs.append(fit(u, v, HN.sum(1))[1][0])
        sr = spearmanr(d, x); r.update(spearman=sr[0], spearman_p=sr[1], slope=b[1], se=se, p=2 * norm.sf(abs(b[1] / se)), control_slope=np.mean(cs), own_low=x[th == 0].mean(), own_mid=x[th == 1].mean(), own_high=x[th == 2].mean(), own_all=x.mean(), own_UMI=int(y.sum()))
    rows.append(r)
D = pd.DataFrame(rows); print("@@OWN"); print(D.round(4).to_csv(sep="|", index=False)); D.to_csv(f"{O}/own_gene.tsv", sep="\t", index=False); q = D.dropna(subset=["slope"]); print("TFs with the own gene measured", len(q), "slope below 0:", (q.slope < 0).sum(), "with p < .05:", ((q.slope < 0) & (q.p < .05)).sum(), "slope above 0 with p < .05:", ((q.slope > 0) & (q.p < .05)).sum(), "slope below the control slope:", (q.slope < q.control_slope).sum(), "median slope", q.slope.median(), "control", q.control_slope.median(), "Spearman below 0:", (q.spearman < 0).sum(), "p < .05:", ((q.spearman < 0) & (q.spearman_p < .05)).sum(), "median", q.spearman.median(), "own gene left, lowest / highest third, median", q.own_low.median(), q.own_high.median(), "lower in the highest third:", (q.own_high < q.own_low).sum(), flush=True)
LF, ZI, KS, CS = [np.zeros((len(T8), G_), np.float32) for _ in range(4)]; FL, FZ = np.zeros((ND_, len(T8), G_), np.float32), np.zeros((ND_, len(T8)))
mem = [np.flatnonzero(gN == g) for g in range(nf)]
for i, ix in enumerate(IX):
    LF[i], ZI[i], KS[i], CS[i], d9, e, n0 = model(Y[ix], tC[ix], dC[ix], gC[ix], HN, SN, NN); ng = np.bincount(gC[ix], minlength=nf)
    if i == 0:  # direct fit of 12 genes as a check
        for j in rng.choice(np.flatnonzero(np.asarray(Y[ix].sum(0)).ravel() > 20), 12, replace=False):
            y = Y[ix][:, j].toarray().ravel(); X_ = np.c_[np.ones(len(ix)), dC[ix]]; b = np.array([np.log(y.sum() / tC[ix].sum()), 0.])
            for _ in range(60): mu = tC[ix] * np.exp(X_ @ b); b += np.clip(np.linalg.solve((X_ * mu[:, None]).T @ X_, X_.T @ (y - mu)), -1, 1)
            assert abs(b[1] - KS[i, j]) < 1e-2, (b[1], KS[i, j])
        print("direct fit agrees", flush=True)
    for r in range(ND_):
        p = np.concatenate([rng.choice(mem[g], min(int(ng[g]), int(NN[g]) - 2), replace=False) for g in np.flatnonzero(ng)]); f = model(YN[p], tN[p], dN[p], gN[p], HN - Hs(tN[p], dN[p], gN[p]), SN - Ss(YN[p], dN[p], gN[p]), NN - np.bincount(gN[p], minlength=nf)); FL[r, i] = f[0]; FZ[r, i] = (np.abs(f[1][OK[i]]) >= 2.5).mean()
    print(T8[i], len(ix), "d90", round(d9, 3), "genes at the slope limit", e, "without a count", n0, flush=True)
np.savez_compressed(f"{O}/dose_model.npz", tfs=np.array(T8), genes=UG, lfc=LF, z=ZI, slope_kd=KS, slope_control=CS, fake_lfc=FL, fake_share_z=FZ, cells=np.array([len(x) for x in IX])); print("done")
