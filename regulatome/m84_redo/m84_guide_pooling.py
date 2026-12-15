# m84 (SPEC.md, "Guide pairs pooled"), snapatac2 env: z of TFs with several guide pairs, pairs averaged (now), cells pooled, each pair alone; the same in 200 control draws; corrected matrix in a new file.
import os, numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("Z0, F0, C0 = both_(")]; exec(s)
O = f"{R}/m84_redo/out/guide_pooling"; os.makedirs(O, exist_ok=True); M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); OK = M8["OK"]; Z = M8["Z"].copy(); ug = list(np.array(UG).astype(str)); CT = (2, 2.5, 3); ND_ = 200
un = {}; [un.setdefault(AL.get(k[0], k[0]), []).append(k) for k in U]; multi = [t for t in T8 if len(un[t]) > 1]; tfc = np.array([AL.get(g, g) for g in gt]); PO = {t: np.flatnonzero(tfc == t) for t in multi}; print("TFs with several units:", multi)
def draw(ix):
    ng = np.bincount(gem[ix], minlength=nf); n = ng.sum(); sm, ref, var = [np.zeros(ng_) for _ in range(3)]
    for gi in np.flatnonzero(ng): m = min(int(ng[gi]), Na[gi] - 1); ds = np.asarray(NL[gi][rng.choice(Na[gi], m, replace=False)].sum(0)).ravel(); sm += ds * (ng[gi] / m); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m)) * Va[gi]
    return ((sm - ref) / n / np.sqrt(var + 1e-6))[col]
avg = lambda D, t: np.mean([np.mean([D[k] for k in un[t] if k[0] == g], 0) for g in sorted({k[0] for k in un[t]})], 0)
rng = np.random.default_rng(20261219); ROW, COR = [], []; Znew = Z.copy()
for t in multi:
    i = T8.index(t); ok = OK[i]; D = {k: z_(U[k], Ma, Va, Na) for k in un[t]}; a, b = avg(D, t), z_(PO[t], Ma, Va, Na); assert np.abs(a - M8["Z"][i])[ok].max() < 1e-3; Znew[i, ok] = b[ok]
    S = {"pairs averaged (now)": a, "cells pooled": b, **{f"pair {k[0]} {k[1] + 1} alone": D[k] for k in un[t]}}; C = {n: np.zeros(3) for n in S}; V = {n: 0.0 for n in S}
    for _ in range(ND_):
        d = {k: draw(U[k]) for k in un[t]}; X = [avg(d, t), draw(PO[t])] + [d[k] for k in un[t]]
        for n, x in zip(S, X): C[n] += [(np.abs(x[ok]) >= c).sum() for c in CT]; V[n] += (x[ok] ** 2).mean()
    for n, x in S.items():
        ix = np.concatenate([U[k] for k in un[t]]) if n.startswith("pairs") else PO[t] if n.startswith("cells") else U[[k for k in un[t] if n == f"pair {k[0]} {k[1] + 1} alone"][0]]; r = [(np.abs(x[ok]) >= c).sum() for c in CT]; gs_ = sorted({k[0] for k in un[t]}) if not n.startswith("pair ") else [n.split()[1]]; kd = []
        for g in gs_:
            j = ow.get(g); q = ix[gt[ix] == g]
            if j is not None and len(q): w = np.bincount(gem[q], minlength=nf).astype(float); kd.append(f"{g} {np.expm1(L[q][:, j].toarray()).mean() / ((w * CP[:, j]).sum() / w.sum()):.2f}")
        ROW.append(dict(TF=t, how=n, cells=len(ix), **{f"z{c}": int(v) for c, v in zip(CT, r)}, **{f"chance_z{c}": v / ND_ for c, v in zip(CT, C[n])}, control_SD=np.sqrt(V[n] / ND_), own_gene=", ".join(kd)))
    K_ = un[t]; COR += [dict(TF=t, a=f"{p[0]} {p[1] + 1}", b=f"{q[0]} {q[1] + 1}", r=np.corrcoef(D[p][ok], D[q][ok])[0, 1]) for x, p in enumerate(K_) for q in K_[x + 1:]]; print(t, flush=True)
A = pd.DataFrame(ROW); print("@@NINE"); print(A.round(2).to_csv(sep="|", index=False)); print("@@R"); print(pd.DataFrame(COR).round(3).to_csv(sep="|", index=False)); A.to_csv(f"{O}/nine_TFs.tsv", sep="\t", index=False); pd.DataFrame(COR).to_csv(f"{O}/pair_correlation.tsv", sep="\t", index=False)
np.savez_compressed(f"{O}/benchmark_all_cells_guides_pooled.npz", **{k: (Znew.astype(np.float32) if k == "Z" else M8[k]) for k in M8.files}, pooled_tfs=np.array(multi)); Q = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); ch = Q["chance"][[list(Q["rules"].astype(str)).index(r) for r in ("|z| >= 2 (now)", "|z| >= 2.5", "|z| >= 3")]].mean(1); one = np.array([t not in multi for t in T8]); az = np.where(OK, np.abs(np.nan_to_num(Z)), 0); an = np.where(OK, np.abs(np.nan_to_num(Znew)), 0)
for x, c in enumerate(CT): print(f"@@ONE one-pair TFs {one.sum()}, |z| >= {c}: real {(az[one] >= c).sum()} chance {ch[x][one].sum():.0f} ratio {(az[one] >= c).sum() / ch[x][one].sum():.2f} | nine averaged {(az[~one] >= c).sum()}, pooled {(an[~one] >= c).sum()}")
K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); top = lambda n: (np.where(OK, K[n], 0) > 0) & (np.where(OK, K[n], 0) <= 1000); s69 = top("Current ABC").any(1); rg = np.random.default_rng(20261214)
for tn, Y in (("now", az), ("pooled", an)):
    T = Y >= 2.5; n = T.sum(1); print("@@TOTAL", tn, "targets", n.sum(), "TFs with 50+", (n >= 50).sum(), "median", np.median(n), "least", n.min(), T8[n.argmin()])
    for m in ("Current ABC", "Own binding", "Denoised ATAC"):
        l, t, ok = top(m)[s69], T[s69], OK[s69]; k = l.sum(1); h = (l & t).sum(); e = (k * t.sum(1) / ok.sum(1)).sum(); H = l.astype(np.float32) @ t.T.astype(np.float32); N_ = len(l); p = np.array([H[rg.permutation(N_), np.arange(N_)].sum() for _ in range(10000)]); print("@@MODEL", tn, m, f"targets {t.sum()} hits {h} precision {100 * h / k.sum():.2f} recall {100 * h / t.sum():.2f} over random {h / e:.3f} over swapped {h / p.mean():.3f} p {(1 + (p >= h).sum()) / 10001:.3f}")
print("done")
