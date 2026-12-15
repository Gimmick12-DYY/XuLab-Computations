# m84 (SPEC.md, "Stage 1 benchmark at |z| >= 2.5"): Stage 1 figures and tables against the all-cell knockdowns at |z| >= 2.5. Link lists unchanged (top 1,000 genes per TF). TF order of the |z| >= 2 figures.
import sys, os, glob; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
for f in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf"): font_manager.fontManager.addfont(f)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "axes.spines.top": False, "axes.spines.right": False}); ZC = 2.5
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out/stage1_z2p5"; PL = f"{R}/m84_redo/plots/stage1_z2p5"; [os.makedirs(x, exist_ok=True) for x in (O, f"{PL}/candidate_list_cuts")]
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TF = M8["tfs"].astype(str); OK = M8["OK"]; Z = np.where(OK, np.abs(np.nan_to_num(M8["Z"])), 0); T2, T = OK & (Z >= 2), OK & (Z >= ZC); D = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); ri = list(D["rules"].astype(str)).index("|z| >= 2.5"); assert (D["T"][ri] == T).all() and T.sum() == 20776
K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); assert (K["tfs"].astype(str) == TF).all() and (K["genes"].astype(str) == M8["genes"].astype(str)).all()
MOD = {"old_abc": ("Current ABC", "#9A9A9A", "#D9D9D9", "Old ABC"), "binding_bc": ("Own binding", "#D98C1F", "#F0D1A5", "Binding-BC"), "denoised_atac_bc": ("Denoised ATAC", "#3B6FB6", "#B1C5E2", "Denoised ATAC-BC")}; CAP = [250, 500, 1000, 2000, 3000, 5000, 0]; PC = [25, 10, 5]; LS = {}
for m, v in MOD.items():
    rk = np.where(OK, K[v[0]], 0); o = np.argsort(np.where(rk > 0, rk, 10 ** 9), axis=1, kind="stable"); x = np.zeros_like(rk); np.put_along_axis(x, o, np.arange(1, rk.shape[1] + 1)[None], 1); n0 = (rk > 0).sum(1); LS[m] = {**{("no cap" if not c else f"top {c:,}"): (rk > 0) & (rk <= (c or 10 ** 9)) for c in CAP}, **{f"top {q} %": (rk > 0) & (x <= np.ceil(n0 * q / 100 - 1e-9)[:, None]) for q in PC}}
B0 = LS["old_abc"]["top 1,000"]; s69 = B0.any(1); q0 = pd.DataFrame(dict(TF=TF, p=100 * (B0 & T2).sum(1) / np.maximum(B0.sum(1), 1)))[s69].sort_values(["p", "TF"], ascending=[False, True], kind="stable"); ix = q0.index.values; ex = [i for i in range(len(TF)) if not s69[i]]
s26 = np.zeros(len(TF), bool); s26[np.argsort(-T2.sum(1), kind="stable")[:26]] = True
def score(L, u, swap=True):
    L, t, ok = L[u], T[u], OK[u]; n = L.sum(1); h = int((L & t).sum()); e = (n * t.sum(1) / ok.sum(1)).sum(); r = dict(TFs_with_list=int((n > 0).sum()), median_genes=float(np.median(n)), TFs_under_100_genes=int((n < 100).sum()), genes=int(n.sum()), hits=h, precision=100 * h / max(n.sum(), 1), recall=100 * h / t.sum(), hits_over_random=h / e)
    if swap: W = n > 0; H = L[W].astype(np.float32) @ t[W].T.astype(np.float32); a = int(W.sum()); rng = np.random.default_rng(20261214); p = np.array([H[rng.permutation(a), np.arange(a)].sum() for _ in range(10000)]); r.update(own_over_swapped=h / p.mean(), swap_p=(1 + (p >= h).sum()) / 10001)
    return r
G = {"69 TFs": s69, "26 TFs, most targets at |z| >= 2": s26, "77 TFs": np.ones(len(TF), bool)}; S = pd.DataFrame([dict(TFs=g, model=v[3], list=c, **score(LS[m][c], u, c in ("top 1,000", "top 25 %", "top 10 %", "top 5 %"))) for g, u in G.items() for m, v in MOD.items() for c in LS[m]])
def per(idx):
    P = pd.DataFrame(dict(TF=TF[idx], targets=T[idx].sum(1), targets_z2=T2[idx].sum(1)))
    for m in MOD:
        for c in ("top 1,000", "top 25 %", "top 10 %"): L = LS[m][c][idx]; n = L.sum(1); h = (L & T[idx]).sum(1); P[f"{m} {c} genes"], P[f"{m} {c} hits"] = n, h; P[f"{m} {c} precision %"] = np.where(n > 0, 100 * h / np.maximum(n, 1), np.nan); P[f"{m} {c} recall %"] = np.where(P.targets > 0, 100 * h / np.maximum(P.targets, 1), np.nan)
    return P
P = per(ix); PX = per(ex)
def vert(q, left, right, xl, name, few=None, title=None, leg=None, fs=6.2):  # left, right: lists of (column, colour, light colour)
    f, ax = plt.subplots(1, 2, figsize=(4.4, 7.4), sharey=True); y = np.arange(len(q)); few = np.zeros(len(q), bool) if few is None else few
    for x, bars, (t, lim) in zip(ax, (left, right), xl):
        h = .76 / len(bars)
        for k, (c, a, b) in enumerate(bars):
            v = q[c].fillna(0).values; yy = y + (k - (len(bars) - 1) / 2) * h; x.barh(yy, v, h, color=np.where(few, b, a), lw=0)
            for i in np.flatnonzero(v > lim): x.text(lim * .99, yy[i], f"{v[i]:.0f}", ha="right", va="center", fontsize=fs); print("past the axis", name, c, q.TF.values[i], round(v[i], 1))
        x.set_xlim(0, lim); x.set_xlabel(t, fontsize=11); x.tick_params(axis="x", labelsize=9, width=.7, length=3); x.tick_params(axis="y", length=0); [s.set_linewidth(.7) for s in x.spines.values()]; x.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4)); x.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax[0].set_yticks(y, q.TF, fontsize=fs); ax[0].set_ylim(len(q) - .4, -.6)
    if title: f.suptitle(title, fontsize=13, y=.995)
    if leg: f.legend([matplotlib.patches.Patch(color=c) for c, _ in leg], [l for _, l in leg], frameon=False, fontsize=8.5, loc="upper center", ncol=3, columnspacing=1, handlelength=1.2, bbox_to_anchor=(.55, 1.0))
    f.subplots_adjust(left=.165, right=.97, top=.955, bottom=.075, wspace=.1); f.savefig(f"{PL}/{name}_vertical.png", dpi=300); plt.close(f)
few = (P.targets < 50).values
for c, sub, tag in (("top 1,000", "", ""), ("top 25 %", "candidate_list_cuts/", "_top25pct"), ("top 10 %", "candidate_list_cuts/", "_top10pct")):
    lim = {k: 1.06 * max(np.nanmax(P[f"{m} {c} {k} %"].values[((P[f"{m} {c} genes"] >= 10) & (P.targets >= 10)).values]) for m in MOD) for k in ("precision", "recall")}; print("axis limits", c, {k: round(v, 1) for k, v in lim.items()})
    for m, v in MOD.items(): vert(P, [(f"{m} {c} precision %", v[1], v[2])], [(f"{m} {c} recall %", v[1], v[2])], [("Precision (%)", lim["precision"]), ("Recall (%)", lim["recall"])], f"{sub}per_tf_precision_recall_{m}{tag}", few, v[3])
vert(P, [("targets", "#C8553D", "#C8553D")], [(f"{m} top 1,000 genes", v[1], v[1]) for m, v in MOD.items()], [("Perturb-seq targets", P.targets.max() * 1.05), ("Linked genes", 1050)], "per_tf_target_gene_counts", leg=[(v[1], v[3]) for v in MOD.values()])
L = np.load(f"{R}/m85_weak_signal/out/hg38_fix/chip_abc_lists.npz", allow_pickle=True); CH = {k.split("|")[1]: L[k] for k in L.files if k.startswith(("a3", "b "))}; assert len(CH) == 19 and (L["genes"].astype(str) == M8["genes"].astype(str)).all(); tl = list(TF); CM = np.zeros_like(OK)
for t, v in CH.items(): CM[tl.index(t)] = v & OK[tl.index(t)]
cs = [tl.index(t) for t in CH]; c2 = pd.Series({TF[i]: (CM[i] & T2[i]).sum() / CM[i].sum() for i in sorted(cs, key=lambda i: TF[i] not in ("CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF282", "ZNF777"))}).sort_values(ascending=False, kind="stable"); ci = [tl.index(t) for t in c2.index]; Q = per(ci); Q.insert(3, "ChIP-seq ABC genes", CM[ci].sum(1)); Q.insert(4, "ChIP-seq ABC hits", (CM & T)[ci].sum(1)); Q["chip precision %"] = 100 * Q["ChIP-seq ABC hits"] / Q["ChIP-seq ABC genes"]; Q["chip recall %"] = np.where(Q.targets > 0, 100 * Q["ChIP-seq ABC hits"] / np.maximum(Q.targets, 1), np.nan)
bars = lambda k: [(f"old_abc top 1,000 {k} %", "#9A9A9A", "#D9D9D9"), (f"binding_bc top 1,000 {k} %", "#D98C1F", "#F0D1A5"), (f"chip {k} %", "#2E7D5B", "#ABCBBD")]; lm = {k: 1.06 * max(np.nanmax(Q[c].values[((Q.targets >= 10)).values]) for c, _, _ in bars(k)) for k in ("precision", "recall")}
vert(Q, bars("precision"), bars("recall"), [("Precision (%)", lm["precision"]), ("Recall (%)", lm["recall"])], "per_tf_precision_recall_chip_seq_abc", (Q.targets < 50).values, leg=[("#9A9A9A", "Old ABC"), ("#D98C1F", "Binding-BC"), ("#2E7D5B", "ChIP-seq ABC")], fs=9)
good = ["CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777", "ZNF282", "FOXK1", "MBD3", "RBPJ", "ZNF143", "ZNF768"]; um = lambda f: np.array([t in CH and f(t) for t in TF]); CS = pd.DataFrame([dict(TFs=g, model=n, **score(M, u)) for g, u in (("19 TFs", um(lambda t: True)), ("18 TFs, without CTCF", um(lambda t: t != "CTCF")), ("11 TFs, 25 % or more of ChIP peaks in ATAC", um(lambda t: t in good)), ("10 of these, without CTCF", um(lambda t: t in good and t != "CTCF"))) for n, M in (("ChIP-seq ABC", CM), ("Binding-BC", LS["binding_bc"]["top 1,000"]), ("Old ABC", B0))])
n = T.sum(1); ch = D["chance"][ri].mean(0); rp = (T & (D["repeats"][ri] >= 10)).sum(1); o5 = np.argsort(-n)[:5]; BE = pd.DataFrame([dict(TFs=g, n_TFs=int(u.sum()), targets=int(n[u].sum()), median=float(np.median(n[u])), least=int(n[u].min()), most=int(n[u].max()), TFs_50plus=int((n[u] >= 50).sum()), TFs_20plus=int((n[u] >= 20).sum()), control_cells=ch[u].sum(), real_over_control=n[u].sum() / ch[u].sum(), repeat_pct=100 * rp[u].sum() / n[u].sum(), base_pct=100 * n[u].sum() / OK[u].sum()) for g, u in G.items()]); sp = M8["tf_set"].astype(str); print("@@BENCH"); print(BE.round(2).to_csv(sep="|", index=False)); print("split", {s: (int((sp == s).sum()), int(n[sp == s].sum())) for s in sorted(set(sp))}, "under 50:", ", ".join(f"{t} {k}" for t, k in zip(TF, n) if k < 50), "| five largest hold", round(100 * n[o5].sum() / n.sum(), 1), "%", list(TF[o5]))
print("@@PER_TF TF targets | per model: genes hits (top 1,000), genes hits (top 10 %), genes hits (top 25 %)")
for X in (P, PX):
    for _, r in X.iterrows(): print(r.TF, r.targets, *["| " + ", ".join(f"{r[f'{m} {c} genes']} {r[f'{m} {c} hits']}" for c in ("top 1,000", "top 10 %", "top 25 %")) for m in MOD])
    print("-- TFs outside the 69 --")
print("@@CHIP TF targets | ChIP genes hits | Binding-BC genes hits | old genes hits")
for _, r in Q.iterrows(): print(r.TF, r.targets, "|", r["ChIP-seq ABC genes"], r["ChIP-seq ABC hits"], "|", r["binding_bc top 1,000 genes"], r["binding_bc top 1,000 hits"], "|", r["old_abc top 1,000 genes"], r["old_abc top 1,000 hits"])
print("@@CHIP_POOLED"); print(CS.round(3).to_csv(sep="|", index=False)); print("@@LISTS"); print(S.round(3).to_csv(sep="|", index=False))
for g, u in (("69 TFs", s69),):
    for m in MOD:
        for c in ("top 1,000", "top 25 %", "top 10 %"): l, t = LS[m][c][u], T[u]; h = (l & t).sum(1); e = l.sum(1) * t.sum(1) / OK[u].sum(1); o = np.argsort(-(h - e)); print("gain", m, c, "above random", int((h > e).sum()), "below", int((h < e).sum()), "no hit", int((h == 0).sum()), "without best 2:", round(np.delete(h, o[:2]).sum() / np.delete(e, o[:2]).sum(), 3), [str(x) for x in TF[u][o[:4]]])
NO = pd.DataFrame(dict(note=["Targets: all-cell Perturb-seq, |z| >= 2.5 (owner's decision, 2026-12-15). Link lists unchanged: top 1,000 genes per TF by summed ABC share, own gene left out.", "TF order = precision of the old ABC at |z| >= 2, as in the |z| >= 2 figures. Lighter bars: fewer than 50 targets.", "hits_over_random: hits over the number expected from random tested genes, same list sizes. own_over_swapped: hits over the mean after swapping lists between TFs, 10,000 permutations, one-sided p, not corrected.", "ChIP-seq ABC: ChIP peaks and their signal for all 19 TFs, hg38."]))
with pd.ExcelWriter(f"{O}/stage1_z2p5.xlsx", engine="openpyxl") as w: pd.concat([P.assign(in_69=True), PX.assign(in_69=False)]).round(3).to_excel(w, sheet_name="per_TF", index=False); BE.round(3).to_excel(w, sheet_name="benchmark", index=False); S[S.list.str.contains("cap|,|250|500")].round(4).to_excel(w, sheet_name="list_cap", index=False); S[S.list.str.contains("%")].round(4).to_excel(w, sheet_name="percentile_cut", index=False); Q.round(3).to_excel(w, sheet_name="chip_per_TF", index=False); CS.round(4).to_excel(w, sheet_name="chip_pooled", index=False); NO.to_excel(w, sheet_name="notes", index=False)
print("done")
