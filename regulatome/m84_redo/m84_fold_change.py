# m84 (SPEC.md, "Fold change distribution"), step 2: log2 fold change of linked genes, of random not-linked genes and between control cells only.
import os, sys, glob; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "axes.spines.top": False, "axes.spines.right": False})
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out/fold_change_distribution"; PL = f"{R}/m84_redo/plots/stage1_z2p5/fold_change_distribution"; os.makedirs(PL, exist_ok=True)
D = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); N = np.load(f"{O}/control_draws.npz", allow_pickle=True); M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); TF = M8["tfs"].astype(str); OK = M8["OK"]
assert all((x["tfs"].astype(str) == TF).all() for x in (D, N, K)) and (N["genes"].astype(str) == M8["genes"].astype(str)).all()
F, C, Z = D["lfc"], D["control"], D["Z"]; NF, NZ = N["lfc"], N["z"]; rk = np.where(OK, K["Own binding"], 0); L = (rk > 0) & (rk <= 1000); U = OK & ~L; n2 = (OK & (np.abs(Z) >= 2)).sum(1); s26 = np.zeros(len(TF), bool); s26[np.argsort(-n2, kind="stable")[:26]] = True; A = np.ones(len(TF), bool); hi = C >= 1
cut = {"1.25x": np.log2(1.25), "1.5x": np.log2(1.5), "2x": 1.0}; PT = [1, 5, 25, 50, 75, 95, 99]
def desc(x, z):
    r = dict(n=len(x), mean=x.mean(), SD=x.std(), **{f"p{p}": v for p, v in zip(PT, np.percentile(x, PT))})
    for k, c in cut.items(): r[f"beyond {k} %"], r[f"up {k} %"], r[f"down {k} %"] = 100 * (np.abs(x) >= c).mean(), 100 * (x >= c).mean(), 100 * (x <= -c).mean()
    return {**r, "|z| >= 2.5 %": 100 * (np.abs(z) >= 2.5).mean()}
def noise(m): return np.concatenate([x[m] for x in NF]), np.concatenate([x[m] for x in NZ])
RO = []
for g, u in (("77 TFs", A), ("26 TFs, most targets", s26)):
    for e, h in (("all genes", np.ones_like(OK)), ("control CP10k >= 1", hi), ("control CP10k < 1", ~hi)):
        for n, m in (("linked", L), ("not linked", U)): q = m & h & u[:, None]; RO.append(dict(TFs=g, genes=e, group=n, **desc(F[q], Z[q])))
        q = OK & h & u[:, None]; RO.append(dict(TFs=g, genes=e, group="all tested", **desc(F[q], Z[q]))); RO.append(dict(TFs=g, genes=e, group="control cells only", **desc(*noise(q))))
        q = L & h & u[:, None]; RO.append(dict(TFs=g, genes=e, group="control cells only, linked genes", **desc(*noise(q))))
S = pd.DataFrame(RO); print("@@SUMMARY"); print(S.round(3).to_csv(sep="|", index=False))
for n, m in (("linked", L), ("not linked", U)): t = m & (np.abs(F) >= cut["1.5x"]); print("beyond 1.5x from genes under CP10k 1:", n, f"{100 * (t & ~hi).sum() / t.sum():.1f} %; genes under 1: {100 * (m & ~hi).sum() / m.sum():.1f} %; median control CP10k {np.median(C[m]):.3f}")
# 1,000 random draws of not-linked genes, same number per TF; second set matched on expression (20 bins of control CP10k within the TF)
rng = np.random.default_rng(20261217); ab = {k: np.abs(F) >= c for k, c in cut.items()}; t25 = np.abs(Z) >= 2.5; nl = L.sum(1); DR = []
def stat(x, a, t): return [x.std(), 100 * a.mean(), 100 * t.mean()]
pool = [np.flatnonzero(U[i]) for i in range(len(TF))]; bins = []
for i in range(len(TF)):
    e = np.flatnonzero(OK[i]); b = pd.qcut(pd.Series(C[i, e]).rank(method="first"), 20, labels=False).values; bins.append([(e[(b == k) & U[i, e]], int(((b == k) & L[i, e]).sum())) for k in range(20)])
for g, u in (("77 TFs", A), ("26 TFs, most targets", s26)):
    ii = np.flatnonzero(u); ob = stat(F[L & u[:, None]], ab["1.25x"][L & u[:, None]], t25[L & u[:, None]]); dr = {"plain": [], "same expression": []}
    for _ in range(1000):
        for w in dr:
            x = [];
            for i in ii: j = rng.choice(pool[i], nl[i], replace=False) if w == "plain" else np.concatenate([rng.choice(q, k, replace=len(q) < k) for q, k in bins[i] if k and len(q)]) if nl[i] else np.array([], int); x.append(i * F.shape[1] + j)
            x = np.concatenate(x).astype(int); dr[w].append(stat(F.ravel()[x], ab["1.25x"].ravel()[x], t25.ravel()[x]))
    for w, v in dr.items():
        v = np.array(v)
        for k, n in enumerate(("SD", "beyond 1.25x %", "|z| >= 2.5 %")): DR.append(dict(TFs=g, random=w, value=n, linked=ob[k], random_mean=v[:, k].mean(), random_low=np.percentile(v[:, k], 2.5), random_high=np.percentile(v[:, k], 97.5), random_min=v[:, k].min(), random_max=v[:, k].max(), share_of_draws_at_or_above=(v[:, k] >= ob[k]).mean()))
DR = pd.DataFrame(DR); print("@@DRAWS"); print(DR.round(4).to_csv(sep="|", index=False))
bi = np.round(np.arange(-1.5, 1.501, .05), 2); ba = np.round(np.arange(0, 1.501, .05), 2); HI = []; print("@@HIST under | counts | over")
nx = noise(OK)[0]; VX = {"linked": F[L], "not linked": F[U], "control cells only (10 draws)": nx}
for nme, e, f in (("log2 fold change", bi, lambda x: x), ("|log2 fold change|", ba, np.abs)):
    for g, x in VX.items(): x = f(x).astype(float); h = np.histogram(x, e)[0]; lo, up = int((x < e[0]).sum()), int((x > e[-1]).sum()); assert h.sum() + lo + up == len(x); print(nme, g, "|", lo, "|", " ".join(map(str, h)), "|", up); HI += [dict(value=nme, group=g, bin_from=a, bin_to=b, n=int(v)) for a, b, v in zip(e[:-1], e[1:], h)] + [dict(value=nme, group=g, bin_from=np.nan, bin_to=np.nan, n=lo + up)]
T2 = OK & (np.abs(Z) >= 2); rA = np.where(OK, K["Current ABC"], 0); B0 = (rA > 0) & (rA <= 1000); s69 = B0.any(1); q0 = pd.DataFrame(dict(TF=TF, p=100 * (B0 & T2).sum(1) / np.maximum(B0.sum(1), 1)))[s69].sort_values(["p", "TF"], ascending=[False, True], kind="stable"); od = list(q0.index) + [i for i in range(len(TF)) if not s69[i]]; own = (N["own_kd"] + .1) / (N["own_control"] + .1); TB = []
for i in od: l, n, z = F[i, L[i]], F[i, U[i]], NF[:, i][:, OK[i]].ravel(); c = cut["1.25x"]; TB.append(dict(TF=TF[i], in_69=bool(s69[i]), cells=int(N["cells"][i]), linked_genes=len(l), SD_linked=l.std() if len(l) > 1 else np.nan, SD_not_linked=n.std(), SD_control_only=z.std(), beyond_1_25x_linked=100 * (np.abs(l) >= c).mean() if len(l) else np.nan, beyond_1_25x_not_linked=100 * (np.abs(n) >= c).mean(), beyond_1_25x_control_only=100 * (np.abs(z) >= c).mean(), own_gene_fold_change=own[i], own_gene_control_CP10k=N["own_control"][i]))
TB = pd.DataFrame(TB); print("@@PER_TF"); print(TB.round(3).to_csv(sep="|", index=False)); r = TB.SD_not_linked / TB.SD_control_only; print("SD real / control only per TF: median", round(r.median(), 3), "range", round(r.min(), 3), round(r.max(), 3), "above 1.1:", int((r > 1.1).sum()), "| SD linked above not linked:", int((TB.SD_linked > TB.SD_not_linked).sum()), "| beyond 1.25x linked above not linked:", int((TB.beyond_1_25x_linked > TB.beyond_1_25x_not_linked).sum()), "of", int((TB.linked_genes > 0).sum()))
with pd.ExcelWriter(f"{O}/fold_change_distribution.xlsx", engine="openpyxl") as w: S.round(4).to_excel(w, sheet_name="summary", index=False); DR.round(5).to_excel(w, sheet_name="random_draws", index=False); TB.round(4).to_excel(w, sheet_name="per_TF", index=False); pd.DataFrame(HI).to_excel(w, sheet_name="histogram", index=False)
G = np.linspace(-1.5, 1.5, 301); st = G[1] - G[0]
def den(x): h = np.histogram(x, np.r_[G - st / 2, G[-1] + st / 2])[0] / len(x) / st; k = np.exp(-.5 * (np.arange(-12, 13) * st / .03) ** 2); return np.convolve(h, k / k.sum(), "same")
def panel(ax, m, t, lw, fs): q = np.zeros_like(OK); q[m] = True; ax.plot(G, den(F[q & U]), color="#9A9A9A", lw=lw, label="Random genes, not linked"); ax.plot(G, den(F[q & L]), color="#D98C1F", lw=lw, label="Linked genes, Binding-BC"); ax.plot(G, den(np.concatenate([x[q & OK] for x in NF])), color="black", lw=lw * .7, ls=(0, (3, 2)), label="Control cells only"); ax.set_xlim(-1.5, 1.5); ax.set_ylim(0); ax.set_title(t, fontsize=fs + 1); ax.tick_params(labelsize=fs - 2, width=.7, length=3); [s.set_linewidth(.7) for s in ax.spines.values()]
f = plt.figure(figsize=(9.2, 4.2)); gs = f.add_gridspec(2, 4, width_ratios=[1.15, 1.15, 1, 1], wspace=.42, hspace=.42, left=.07, right=.985, top=.83, bottom=.13); a = f.add_subplot(gs[:, :2]); panel(a, A, "77 TFs", 1.8, 12); a.set_xlabel("log2 fold change after knockdown", fontsize=12); a.set_ylabel("Density", fontsize=12); tl = list(TF)
for k, t in enumerate(("E4F1", "NRF1", "CTCF", "HP1")): b = f.add_subplot(gs[k // 2, 2 + k % 2]); panel(b, tl.index(t), t, 1.2, 10); b.set_xlabel("log2 fold change", fontsize=9) if k > 1 else None
h, l = a.get_legend_handles_labels(); f.legend([h[1], h[0], h[2]], [l[1], l[0], l[2]], loc="upper center", ncol=3, frameon=False, fontsize=11); f.savefig(f"{PL}/fold_change_distribution.png", dpi=300); print("done")
