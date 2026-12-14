# m77 amendment 1 (SPEC.md): figures of the panel gain. Slide and paper sizes.
import os, sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list
from m77_stats import O, TFS, NT, OK, Z
PL = f"{os.path.dirname(O)}/plots"; os.makedirs(PL, exist_ok=True); W = f"{O}/panel_gain.xlsx"; E = np.load(f"{O}/panel_eval.npz", allow_pickle=True)
COL = {"S1": "#9A9A9A", "C1": "#7FA6DB", "S2": "#D98C1F", "S3": "#C8553D"}; LAB = {"S1": "One TF alone", "C1": "One TF + ATAC", "S2": "All 79 TFs", "S3": "All 79 TFs + relations"}; CM = LinearSegmentedColormap.from_list("d", ["#3B6FB6", "#FFFFFF", "#C8553D"]); CM.set_bad("#DDDDDD")
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
MODE = {"slide": dict(fs=15, tk=13, lw=2.4, ms=6, ax=1.0, s=1.0), "paper": dict(fs=7, tk=6, lw=1.0, ms=2.6, ax=0.5, s=0.45)}
def save(f, n, m): [f.savefig(f"{PL}/{n}_{m}.{e}", dpi=200 if m == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
def sty(a, S): a.tick_params(labelsize=S["tk"], width=S["ax"], length=4 * S["s"]); [a.spines[k].set_linewidth(S["ax"]) for k in a.spines]
SM = pd.read_excel(W, "1_PR_summary"); GC = pd.read_excel(W, "4_gain_curve"); T3 = pd.read_excel(W, "3_per_TF_gain"); x = E["grid"]
for m, S in MODE.items():
    f, ax = plt.subplots(1, 2, figsize=(13 * S["s"], 5.6 * S["s"])); f.subplots_adjust(left=.075, right=.985, bottom=.15, top=.9, wspace=.22)
    for a, sn, t in zip(ax, ("dev", "test"), ("Development TFs (43)", "Test TFs (20)")):
        for r in COL: a.plot(x, E[f"pr|{sn}|{r}|pooled"], color=COL[r], lw=S["lw"], label=LAB[r])
        q = SM[(SM.set == sn) & (SM.score == "Stage 1 list")].iloc[0]; a.axhline(q.base_rate, color="#555555", ls="--", lw=S["lw"] * .5, label="Base rate"); a.plot(q.recall_at_stage1_size, q.precision_at_stage1_size, "D", color="black", ms=S["ms"] * 1.3, label="Stage 1 links", ls="none")
        a.set_xlim(0, 100); a.set_ylim(0, None); a.set_title(t, fontsize=S["fs"]); a.set_xlabel("Recall (%)", fontsize=S["fs"]); a.set_ylabel("Precision (%)", fontsize=S["fs"]); sty(a, S)
    ax[1].legend(frameon=False, fontsize=S["tk"], loc="upper right"); save(f, "panel_gain_pr_curves", m)
    f, ax = plt.subplots(1, 2, figsize=(11.5 * S["s"], 5.2 * S["s"])); f.subplots_adjust(left=.09, right=.985, bottom=.16, top=.96, wspace=.28); ks = [0, 1, 3, 10, 30, 79]
    for a, c, yl in zip(ax, ("AP_pooled", "precision_at_recall10"), ("Average precision (%)", "Precision at 10% recall (%)")):
        for sn, col, lb in (("dev", "#B9B4A6", "Development TFs"), ("test", "#D98C1F", "Test TFs")): q = GC[GC.set == sn].set_index("k").loc[ks]; v = q[f"{c} mean"].values; a.errorbar(range(len(ks)), v, yerr=[v - q[f"{c} min"].values, q[f"{c} max"].values - v], color=col, marker="o", lw=S["lw"], ms=S["ms"], capsize=4 * S["s"], elinewidth=S["lw"] * .5, label=lb)
        a.set_xticks(range(len(ks)), ks); a.set_xlabel("Number of panel TFs added", fontsize=S["fs"]); a.set_ylabel(yl, fontsize=S["fs"]); sty(a, S)
    ax[0].legend(frameon=False, fontsize=S["tk"], loc="best"); save(f, "panel_gain_curve", m)
    GO = {"other": ("#D98C1F", "Other TFs"), "broad": ("#3B6FB6", "Broad TFs"), "no linked genes": ("#7A4FA3", "No peaks")}; D = T3.copy(); D["o"] = D.set.map({"dev": 0, "test": 1}); D = D.sort_values(["o", "gain_AP"], ascending=[True, False]); xp = np.arange(len(D)) + 1.5 * D.o.values
    f, a = plt.subplots(figsize=(18 * S["s"], 6.2 * S["s"])); f.subplots_adjust(left=.055, right=.99, bottom=.2, top=.92); a.axhline(0, color="#555555", lw=S["ax"])
    for g, (c, lb) in GO.items(): k = (D.group == g).values; a.errorbar(xp[k], D.gain_AP.values[k], yerr=[(D.gain_AP - D.gain_AP_lo).values[k], (D.gain_AP_hi - D.gain_AP).values[k]], fmt="o", color=c, ms=S["ms"], elinewidth=S["lw"] * .5, label=lb)
    a.axvline(xp[(D.o == 1).values][0] - 1.25, color="#BBBBBB", lw=S["ax"]); a.set_xticks(xp, D.TF, rotation=90, fontsize=12 if m == "slide" else 5.5); a.set_xlim(-1, xp[-1] + 1); a.set_ylabel("Gain in average precision (points)", fontsize=S["fs"]); sty(a, S); a.tick_params(axis="x", labelsize=12 if m == "slide" else 5.5)
    for o, t in ((0, "Development TFs"), (1, "Test TFs")): a.text(xp[(D.o == o).values].mean(), 1.02, t, transform=a.get_xaxis_transform(), ha="center", fontsize=S["fs"])
    a.legend(frameon=False, fontsize=S["tk"], loc="upper right"); save(f, "panel_gain_per_TF", m)
Y = np.where(OK, Z, 0); L = leaves_list(linkage(np.corrcoef(Y), "average", optimal_ordering=True)); hi = np.nanpercentile(np.abs(np.r_[E["M_S1"].ravel(), E["M_S2"].ravel()]), 98)
for m, (w, fl, fa) in {"slide": (27, 12, 18), "paper": (18.5, 6.5, 9)}.items():
    h = w * .53; f = plt.figure(figsize=(w, h)); hb = None
    for c, (r, t) in enumerate((("S1", LAB["S1"]), ("S2", LAB["S2"]))):
        a = f.add_axes([.06 + c * .465, .12, .42, .42 / .53]); hb = a.imshow(E[f"M_{r}"][np.ix_(L, L)], cmap=CM, vmin=-hi, vmax=hi, interpolation="nearest")
        for k in range(NT): a.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, ec="black", lw=1.2 if m == "slide" else .6))
        a.set_xticks(range(NT), TFS[L], rotation=90, fontsize=fl); a.set_yticks(range(NT), TFS[L], fontsize=fl); a.tick_params(length=0); [a.spines[k].set_visible(True) for k in a.spines]; a.set_title(t, fontsize=fa); a.set_xlabel("Actual: knockdown of TF", fontsize=fa)
        if c == 0: a.set_ylabel("Predicted: response to knockdown of TF", fontsize=fa)
    cb = f.colorbar(hb, cax=f.add_axes([.955, .35, .008, .3])); cb.set_ticks([-hi, 0, hi], labels=[f"{-hi:.2f}", "0", f"{hi:.2f}"]); cb.ax.tick_params(labelsize=fl); cb.set_label("Spearman rho", fontsize=fa); save(f, "panel_gain_matrix", m)
print("done")
