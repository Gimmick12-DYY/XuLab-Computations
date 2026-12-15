# m84 (SPEC.md, "Cell choice, side test"), snapatac2 env: z per TF for each way to choose the knockdown cells; the same for control cells put through the same choice; cell halves. Reading of m78_controls.py. The benchmark is not changed.
import os, numpy as np, pandas as pd
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; _s = open(f"{R}/m78_cell_selection_check/m78_controls.py").read(); exec(_s[:_s.index("npct = NC.groupby")])
O = f"{R}/m84_redo/out/cell_choice"; os.makedirs(O, exist_ok=True); M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); OK = M8["OK"]; assert (M8["genes"].astype(str) == UG).all(); ZC, NF_, NS = 2.5, 20, 10
del CPN; import gc as gc_mod; gc_mod.collect(); print("stored type of the control matrix", N_.dtype, "values", N_.nnz, flush=True)
def moments(gn, ng):
    m = np.flatnonzero(gn >= 0); W = sp.csr_matrix((np.ones(len(m), N_.dtype), (gn[m], m)), shape=(ng, len(NC))); n = np.bincount(gn[m], minlength=ng).astype(float); a = (W @ N_).toarray().astype(float); b = (W @ N2).toarray().astype(float); d = np.maximum(n, 1)[:, None]; mu = a / d; return mu, np.maximum(b / d - mu ** 2, 0) * d / np.maximum(d - 1, 1), n, a
def z_(X, g, mo):  # X: cells x genes, g: control group of each cell; groups with fewer than 3 controls left out
    M, V, N, _ = mo; k = N[g] >= 3; X, g = X[np.flatnonzero(k)], g[k]
    if len(g) < 10: return None
    w = np.bincount(g, minlength=len(N)).astype(float); u = np.flatnonzero(w); w = w[u]; n = w.sum(); return (((np.asarray(X.mean(0)).ravel() - (w[:, None] * M[u]).sum(0) / n)) / np.sqrt(((w / n ** 2 + w ** 2 / n ** 2 / N[u])[:, None] * V[u]).sum(0) + 1e-6))[col]
def take(g, mem, N, rng): return [(q, rng.choice(mem[q], min(int(c), int(N[q]) - 2), replace=False)) for q, c in enumerate(np.bincount(g, minlength=len(N))) if c and N[q] >= 3]
def fake(g, mem, mo, rng):
    M, V, N, SU = mo; w = np.bincount(g, minlength=len(N)).astype(float); P = take(g, mem, N, rng); n = sum(w[q] for q, _ in P); sm, ref, var = np.zeros(ng_), np.zeros(ng_), np.zeros(ng_)
    for q, r in P: m = len(r); ds = np.asarray(N_[r].sum(0)).ravel(); sm += ds * (w[q] / m); ref += w[q] * (SU[q] - ds) / (N[q] - m); var += (w[q] / n ** 2 + w[q] ** 2 / n ** 2 / (N[q] - m)) * V[q]
    return ((sm - ref) / n / np.sqrt(var + 1e-6))[col]
mem_ = lambda gn, ng: (lambda o, c: np.split(o, np.cumsum(c)[:-1]))(np.argsort(np.where(gn < 0, ng, gn), kind="stable")[: (gn >= 0).sum()], np.bincount(gn[gn >= 0], minlength=ng))
gt = S.gene_target.values.astype(str); tfc = np.array([AL.get(g, g) for g in gt]); IX = [np.flatnonzero(tfc == t) for t in T8]; gN, gC = NC.gem.values, C.gem.values
rng = np.random.default_rng(20261221); half = [np.zeros(len(NC), bool) for _ in range(NS)]
for h in half: r = pd.Series(rng.random(len(NC))).groupby(gN).rank().values; h[:] = r % 2 == 1
NC["ns"], C["ns"] = NC.sg / NC.total, C.sg / C.total; hiN = NC.groupby("gem").ns.rank(pct=True).values > .5; hiC = C.groupby("gem").ns.rank(pct=True).values > .5
on, oc = {g: np.asarray(N_[:, j].todense()).ravel() for g, j in ow.items()}, {g: L[:, j].toarray().ravel() for g, j in ow.items()}; low = lambda x, g: (x == 0) | (x < np.median(on[g])); kD = np.ones(len(C), bool)
for g in tars:
    if g in ow: i = np.flatnonzero(gt == g); kD[i] = low(oc[g][i], g)
SEL = {"a all cells": IX, "b controls matched on sgRNA": IX, "c top half by sgRNA per UMI": [i[hiC[i]] for i in IX], "d escapers removed": [i[kD[i]] for i in IX]}
SEL["a, random, as many as c"] = [np.sort(rng.permutation(i)[:hiC[i].sum()]) for i in IX]; SEL["a, random, as many as d"] = [np.sort(rng.permutation(i)[:kD[i].sum()]) for i in IX]
own_ = [np.isin(UG, [g for g in tars if AL.get(g, g) == t] + [t]) for t in T8]; shape = (len(T8), len(UG)); REAL, FAKE, HALF, CALL = {}, {}, {}, {}
A0 = lambda: np.zeros(shape, np.float32); put = lambda A, i, z: A.__setitem__(i, np.where(OK[i], z, 0) if z is not None else np.nan)
gg, gc_, ngg = strata("sg"); G0 = {"lane": (gN, gC, nf), "sg": (gg, gc_, ngg), "cut": (np.where(hiN, gN, -1), gC, nf)}; HOW = {"a all cells": "lane", "a, random, as many as c": "lane", "a, random, as many as d": "lane", "b controls matched on sgRNA": "sg", "c top half by sgRNA per UMI": "cut"}
PERM = [[rng.random(len(C)) for _ in range(NS)]][0]; split = lambda ix, q: (lambda p: (p[: len(p) // 2], p[len(p) // 2:]))(ix[np.argsort(PERM[q][ix])])
print("controls", len(NC), "knockdown cells", len(C), "controls kept by the sgRNA cut", hiN.sum(), flush=True)
for ct, (gn, gc, ng) in G0.items():
    vs = [v for v in HOW if HOW[v] == ct]; mo = moments(gn, ng); me = mem_(gn, ng)
    for v in vs:
        REAL[v] = A0(); FAKE[v] = np.zeros((NF_, len(T8)), int); HALF[v] = np.zeros((NS, 2) + shape, np.float32)
        for i, ix in enumerate(SEL[v]): put(REAL[v], i, z_(L[ix], gc[ix], mo)); FAKE[v][:, i] = [(np.abs(fake(gc[ix], me, mo, rng)[OK[i]]) >= ZC).sum() for _ in range(NF_)]
    if ct == "lane": LM = mo
    for q in range(NS):
        for e in (0, 1):
            hm = moments(np.where(half[q] == (e == 0), gn, -1), ng)
            if ct == "lane": CALL[q, e] = hm
            for v in vs: [put(HALF[v][q, e], i, z_(L[p], gc[p], hm)) for i, ix in enumerate(SEL[v]) for p in [split(ix, q)[e]]]
    print(ct, flush=True)
d = np.abs(REAL["a all cells"] - np.where(OK, M8["Z"], 0)).max(); print("all cells against the corrected matrix, max difference", d); assert d < 1e-2
del mo, hm; gc_mod.collect(); import pickle; pickle.dump((REAL, FAKE, HALF, SEL), open(f"{O}/first_part.pkl", "wb"), 4)
def job_d(i):  # cells with low own-gene expression against controls with low expression of the same gene
    t = T8[i]; rg = np.random.default_rng(1000 + i); gs_ = [g for g in tars if AL.get(g, g) == t]; ix = SEL["d escapers removed"][i]; gp_ = np.array([gs_.index(g) for g in gt[ix]], int) * nf + gC[ix]; lw = [low(on[g], g) if g in ow else np.ones(len(NC), bool) for g in gs_]
    def st(m): x = [moments(np.where(l & m, gN, -1), nf) for l in lw]; return [np.concatenate([y[k] for y in x]) for k in range(4)]
    T1 = np.ones(len(NC), bool); mo = st(T1); me = [z for l in lw for z in mem_(np.where(l, gN, -1), nf)]; H = np.zeros((NS, 2, len(UG)), np.float32); z = z_(L[ix], gp_, mo); fk = [(np.abs(fake(gp_, me, mo, rg)[OK[i]]) >= ZC).sum() for _ in range(NF_)]; ps = pd.Series(gp_, index=ix)
    for q in range(NS):
        for e in (0, 1): p = split(ix, q)[e]; x = z_(L[p], ps[p].values, st(half[q] == (e == 0))); H[q, e] = np.where(OK[i], x, 0) if x is not None else np.nan
    return z, fk, H, np.mean([l.mean() for l in lw])
sub = np.sort(pd.Series(rng.random(len(NC))).groupby(gN).rank().loc[lambda x: x <= 120].index.values); Nsub = N_[sub]; gsub = gN[sub]
def mix(X, g, mo, sb, rg, i):  # responder call, cross-fitted: signature from one half of the cells, two-normal mixture on the other half, controls as the fixed part
    p = rg.permutation(len(g)); h = len(p) // 2; keep = []
    for tr, te in ((p[:h], p[h:]), (p[h:], p[:h])):
        z = z_(X[tr], g[tr], mo)
        if z is None: continue
        z = np.where(OK[i] & (np.abs(z) >= ZC), z, 0)
        if (z != 0).sum() < 5: continue
        w = np.zeros(ng_); w[col] = z; m = mo[0] @ w; c = Nsub[sb] @ w - m[gsub[sb]]; s = (X[te] @ w - m[g[te]] - c.mean()) / c.std(); pi, mu, sd = .5, max(s.mean(), .5), 1.0
        for _ in range(100): f1 = pi * np.exp(-.5 * ((s - mu) / sd) ** 2) / sd; r = f1 / (f1 + (1 - pi) * np.exp(-.5 * s ** 2) + 1e-300); pi = np.clip(r.mean(), 1e-3, .999); mu = (r * s).sum() / r.sum(); sd = max(np.sqrt((r * (s - mu) ** 2).sum() / r.sum()), .3)
        keep.append(te[(r >= .5) & (s > 0)] if mu > 0 else te[:0])
    k = np.concatenate(keep).astype(int) if keep else np.zeros(0, int); return (z_(X[k], g[k], mo) if len(k) >= 10 else None), len(k)
def job_e(i):
    rg = np.random.default_rng(2000 + i); ix = IX[i]; g = gC[ix]; me = job_e.me; al = np.ones(len(sub), bool); z, n = mix(L[ix], g, LM, al, rg, i); fz, fn = [], []
    for _ in range(NF_):
        P = np.concatenate([r for _, r in take(g, me, LM[2], rg)]); gp = gN[P]; W = sp.csr_matrix((np.ones(len(P)), (gp, np.arange(len(P)))), shape=(nf, len(P))); ds = (W @ N_[P]).toarray(); n_ = LM[2] - np.bincount(gp, minlength=nf); SU = LM[3] - ds; x, m = mix(N_[P], gp, (SU / n_[:, None], LM[1], n_, SU), ~np.isin(sub, P), rg, i); fz.append(0 if x is None else int((np.abs(x[OK[i]]) >= ZC).sum())); fn.append(m / len(P))
    H = np.zeros((NS, 2, len(UG)), np.float32)
    for q in range(NS):
        for e in (0, 1): p = split(ix, q)[e]; x, _ = mix(L[p], gC[p], CALL[q, e], half[q][sub] == (e == 0), rg, i); H[q, e] = np.where(OK[i], x, 0) if x is not None else np.nan
    return z, fz, H, n / len(ix), np.mean(fn)
job_e.me = mem_(gN, nf)
with Pool(8) as p: rd = p.map(job_d, range(len(T8)), 1); print("d", flush=True); re_ = p.map(job_e, range(len(T8)), 1); print("e", flush=True)
for v, r in (("d escapers removed", rd), ("e responder call", re_)):
    REAL[v] = A0(); [put(REAL[v], i, x[0]) for i, x in enumerate(r)]; FAKE[v] = np.array([x[1] for x in r]).T; HALF[v] = np.stack([x[2] for x in r], 2)
VS = list(REAL); n25 = np.array([(np.abs(REAL["a all cells"][i]) >= ZC).sum() for i in range(len(T8))]); free = OK.all(0); print("genes tested in all TFs", free.sum())
def halves(H, u):
    o, x, rs, ro, n = [], [], [], [], []
    for q in range(NS):
        a, b = H[q, 0], H[q, 1]; k = np.flatnonzero(u & np.isfinite(a).all(1) & np.isfinite(b).all(1)); n.append(len(k))
        if len(k) < 3: continue
        a, b = a[k], b[k]; f = lambda m, s: (s * m >= ZC).astype(np.float32); U_ = f(a, 1) @ f(b, 1).T + f(a, -1) @ f(b, -1).T; ha, hb = (np.abs(a) >= ZC).sum(1), (np.abs(b) >= ZC).sum(1); sh = 2 * U_ / np.maximum(ha[:, None] + hb[None], 1); e = np.eye(len(k), dtype=bool); o.append(2 * np.trace(U_) / max((ha + hb).sum(), 1)); x.append(sh[~e].mean()); N = []
        for m in (a, b): y = rankdata(m[:, free], axis=1); y -= y.mean(1, keepdims=True); N.append(y / np.sqrt((y ** 2).sum(1, keepdims=True)))
        c = N[0] @ N[1].T; rs.append(np.diag(c).mean()); ro.append(c[~e].mean())
    g = lambda y: 100 * np.mean(y) if y else np.nan; return dict(TFs_in_halves=np.mean(n), repeat_same_TF_pct=g(o), repeat_other_TF_pct=g(x), r_same_TF=np.mean(rs) if rs else np.nan, r_other_TF=np.mean(ro) if ro else np.nan)
s26 = np.load(f"{O}/s26.npy"); cells = {v: np.array([len(i) for i in SEL[v]]) for v in SEL}; cells["e responder call"] = np.array([round(x[3] * len(i)) for x, i in zip(re_, IX)]); rows = []
for un, u in (("26 TFs", s26), ("77 TFs", np.ones(len(T8), bool))):
    for v in VS: r = np.array([(np.abs(np.nan_to_num(z)) >= ZC).sum() for z in REAL[v]]); f = FAKE[v][:, u].sum(1); rows.append(dict(TFs=un, version=v, cells_per_TF=np.median(cells[v][u]), cells_min=cells[v][u].min(), TFs_called=int(np.isfinite(REAL[v][u]).all(1).sum()), targets=int(r[u].sum()), control_targets=f.mean(), control_low=np.percentile(f, 2.5), control_high=np.percentile(f, 97.5), over_control=r[u].sum() / f.mean(), TFs_above_own_controls=int((r[u] > FAKE[v][:, u].max(0)).sum()), **halves(HALF[v], u)))
A = pd.DataFrame(rows); print("@@CELLS"); print(A.round(3).to_csv(sep="|", index=False)); A.to_csv(f"{O}/versions.tsv", sep="\t", index=False)
fold = lambda ix, g, ok: np.expm1(oc[g][ix]).mean() / max(np.expm1(on[g][ok]).mean(), 1e-9); P = pd.DataFrame(dict(TF=T8, strong=s26, cells=cells["a all cells"], cells_c=cells["c top half by sgRNA per UMI"], cells_d=cells["d escapers removed"], controls_kept_d=[x[3] for x in rd], responders_pct=[100 * x[3] for x in re_], fake_responders_pct=[100 * x[4] for x in re_], own_gene_left_a=[np.mean([fold(i[gt[i] == g], g, slice(None)) for g in sorted(set(gt[i])) if g in ow]) for i in IX], own_gene_left_c=[np.mean([fold(i[gt[i] == g], g, hiN) for g in sorted(set(gt[i])) if g in ow]) for i in SEL["c top half by sgRNA per UMI"]]))
for v in VS: P[f"targets {v[:24]}"] = [(np.abs(np.nan_to_num(z)) >= ZC).sum() for z in REAL[v]]; P[f"control {v[:24]}"] = FAKE[v].mean(0)
print("@@PER_TF"); print(P.round(2).to_csv(sep="|", index=False)); P.to_csv(f"{O}/per_tf.tsv", sep="\t", index=False); print("median sgRNA UMI, knockdown all / c:", C.sg.median(), C.sg[hiC].median(), "controls all / c:", NC.sg.median(), NC.sg[hiN].median(), "total UMI c, knockdown / controls", C.total[hiC].median(), NC.total[hiN].median())
np.savez_compressed(f"{O}/versions.npz", tfs=np.array(T8), genes=UG, versions=np.array(VS), Z=np.array([REAL[v] for v in VS])); print("done")
