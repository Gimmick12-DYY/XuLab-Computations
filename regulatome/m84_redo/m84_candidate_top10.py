# m84 (SPEC.md, "Candidate list rule"): per-TF precision and recall when each TF keeps the top 10 % of its linked genes, targets |z| >= 2 and |z| >= 3; pooled for three list rules x three target rules. Diagnostic, new files only.
import sys, os, glob; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "axes.spines.top": False, "axes.spines.right": False})
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out/candidate_top10pct"; PL = f"{R}/m84_redo/plots/candidate_top10pct"; [os.makedirs(x, exist_ok=True) for x in (O, PL)]
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TF = M8["tfs"].astype(str); OK = M8["OK"]; Z = np.where(OK, np.abs(np.nan_to_num(M8["Z"])), 0); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); assert (K["tfs"].astype(str) == TF).all()
MOD = {"old_abc": ("Current ABC", "#9A9A9A", "#D9D9D9", "Old ABC"), "binding_bc": ("Own binding", "#D98C1F", "#F0D1A5", "Binding-BC"), "denoised_atac_bc": ("Denoised ATAC", "#3B6FB6", "#B1C5E2", "Denoised ATAC-BC")}; TG = {z: OK & (Z >= z) for z in (2, 2.5, 3)}; LS = {}
for m, v in MOD.items():
    rk = np.where(OK, K[v[0]], 0); o = np.argsort(np.where(rk > 0, rk, 10 ** 9), axis=1, kind="stable"); x = np.zeros_like(rk); np.put_along_axis(x, o, np.arange(1, rk.shape[1] + 1)[None], 1); n0 = (rk > 0).sum(1)
    LS[m] = {"top 1,000": (rk > 0) & (rk <= 1000), **{f"top {q} %": (rk > 0) & (x <= np.ceil(n0 * q / 100 - 1e-9)[:, None]) for q in (25, 10)}}
s69 = LS["old_abc"]["top 1,000"].any(1); q0 = pd.DataFrame(dict(TF=TF, p=100 * (LS["old_abc"]["top 1,000"] & TG[2]).sum(1) / np.maximum(LS["old_abc"]["top 1,000"].sum(1), 1)))[s69].sort_values(["p", "TF"], ascending=[False, True], kind="stable"); ix = q0.index.values
P = pd.DataFrame(dict(TF=TF[ix], targets_z2=TG[2][ix].sum(1), targets_z3=TG[3][ix].sum(1)))
for m in MOD:
    L = LS[m]["top 10 %"][ix]; n = L.sum(1); P[f"{m} genes"] = n
    for z in (2, 3): h = (L & TG[z][ix]).sum(1); t = TG[z][ix].sum(1); P[f"{m} z{z} hits"] = h; P[f"{m} z{z} precision %"] = np.where(n > 0, 100 * h / np.maximum(n, 1), np.nan); P[f"{m} z{z} recall %"] = np.where(t > 0, 100 * h / np.maximum(t, 1), np.nan)
S = []
for z, T in TG.items():
    for c in ("top 1,000", "top 25 %", "top 10 %"):
        for m, v in MOD.items():
            L, t, ok = LS[m][c][s69], T[s69], OK[s69]; n = L.sum(1); h = int((L & t).sum()); e = (n * t.sum(1) / ok.sum(1)).sum(); W = n > 0; H = L[W].astype(np.float32) @ t[W].T.astype(np.float32); a = int(W.sum()); rng = np.random.default_rng(20261214); p = np.array([H[rng.permutation(a), np.arange(a)].sum() for _ in range(10000)])
            S.append(dict(targets=f"|z| >= {z}", list=c, model=v[3], median_genes=float(np.median(n)), TFs_under_100_genes=int((n < 100).sum()), hits=h, precision=100 * h / n.sum(), recall=100 * h / t.sum(), real_over_random=h / e, real_over_swapped=h / p.mean(), swap_p=(1 + (p >= h).sum()) / 10001))
S = pd.DataFrame(S); 
ex = []
for z in (2, 3):
    T = TG[z][s69]; L = LS["binding_bc"]["top 10 %"][s69]; h = (L & T).sum(1); e = L.sum(1) * T.sum(1) / OK[s69].sum(1); o = np.argsort(-(h - e)); t = TF[s69]
    print("@@WHERE z", z, "hits", h.sum(), "random", round(e.sum(), 1), "TFs with 5 hits or fewer", int((h <= 5).sum()), "no hit", int((h == 0).sum()), "largest gains", [(t[i], int(h[i]), round(e[i], 1)) for i in o[:6]]); [print("   without the", k, "TFs with the largest gain:", round(np.delete(h, o[:k]).sum() / np.delete(e, o[:k]).sum(), 3)) for k in (1, 2, 4)]
    for m in MOD: LL = LS[m]["top 10 %"][s69]; hh = (LL & T).sum(1); ee = LL.sum(1) * T.sum(1) / OK[s69].sum(1); w = ~np.isin(t, ["E4F1", "NRF1", "NME2"]); print("   without E4F1, NRF1, NME2:", m, round(hh[w].sum() / ee[w].sum(), 3), "TFs above random", int((hh > ee).sum()), "below", int((hh < ee).sum()))
print("@@POOLED"); print(S.round(3).to_csv(sep="|", index=False)); print("@@PER_TF TF|targets z2|z3| then per model: genes; z2 hits, precision, recall; z3 hits, precision, recall")
for _, r in P.iterrows(): print(r.TF, r.targets_z2, r.targets_z3, *[f"{r[m + ' genes']}; {r[m + ' z2 hits']}, {r[m + ' z2 precision %']:.1f}, {r[m + ' z2 recall %']:.1f}; {r[m + ' z3 hits']}, {r[m + ' z3 precision %']:.1f}, {r[m + ' z3 recall %']:.1f}" for m in MOD], sep="|")
for m, v in MOD.items(): k = P[f"{m} genes"] < 100; print("under 100 genes", v[3], int(k.sum()), ", ".join(f"{t} {n}" for t, n in zip(P.TF[k], P[f"{m} genes"][k])))
y = np.arange(len(P))
for z in (2, 3):
    big = {m: ((P[f"{m} genes"] >= 10) & (P[f"targets_z{z}"] >= 10)).values for m in MOD}; X = {k: max(np.nanmax(P[f"{m} z{z} {k} %"].values[big[m]]) for m in MOD) * 1.06 for k in ("precision", "recall")}; print("z", z, "axis limits", X); few = (P.targets_z3 < 50).values if z == 3 else np.zeros(len(P), bool)
    for m, v in MOD.items():
        f, ax = plt.subplots(1, 2, figsize=(4.4, 7.4), sharey=True)
        for x, k in zip(ax, ("precision", "recall")): x.barh(y, P[f"{m} z{z} {k} %"].fillna(0), .74, color=np.where(few, v[2], v[1]), lw=0); x.set_xlim(0, X[k]); x.set_xlabel(f"{k.capitalize()} (%)", fontsize=11); x.tick_params(axis="x", labelsize=9, width=.7, length=3); x.tick_params(axis="y", length=0); [s.set_linewidth(.7) for s in x.spines.values()]; x.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        for x, k in zip(ax, ("precision", "recall")):  # a bar past the axis gets its value
            for i, w in enumerate(P[f"{m} z{z} {k} %"].fillna(0).values):
                if w > X[k]: x.text(X[k] * .99, i, f"{w:.0f}", ha="right", va="center", fontsize=6.2, color="black"); print("past the axis", m, z, k, P.TF[i], w)
        ax[0].set_yticks(y, P.TF, fontsize=6.2); ax[0].set_ylim(len(P) - .4, -.6); f.suptitle(v[3], fontsize=13, y=.995); f.subplots_adjust(left=.165, right=.97, top=.955, bottom=.075, wspace=.1); f.savefig(f"{PL}/per_tf_precision_recall_{m}_top10pct_z{z}_vertical.png", dpi=300); plt.close(f)
with pd.ExcelWriter(f"{O}/candidate_top10pct.xlsx", engine="openpyxl") as w: P.round(3).to_excel(w, sheet_name="per_TF", index=False); S.round(4).to_excel(w, sheet_name="pooled", index=False)
print("done")
