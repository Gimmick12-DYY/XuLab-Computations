# m81 (SPEC.md): summary figure, every ABC version against the current links (same list size, all-cell benchmark, 69 TFs with links).
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc"; os.makedirs(f"{B}/plots", exist_ok=True); W = pd.read_excel(f"{B}/out/tf_abc_comparison.xlsx", sheet_name=None); G = "with Stage 1 links"
T1 = W["1_lists"]; T1 = T1[(T1.TFs == G) & (T1.cutoff == 2)].set_index("list"); T2 = W["2_rank_correlation"]; T2 = T2[(T2.TFs == G) & (T2.z == "|z|")].set_index("score")
EL = {"E-atac": "ATAC elements", "E-peak": "own peaks", "E-bin": "5 kb bins"}; RW = [("Current ABC", "Stage 1 links", "ref: summed ABC of linked elements")] + [(f"Own reads{'' if a == 'A-own' else ' × H3K27ac'}, {EL[e]}", f"{e} {a}, top N", f"{e} {a}") for e in EL for a in ("A-own", "A-ownK27")]
OR, GY = "#D98C1F", "#9A9A9A"; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); y = np.arange(len(RW))[::-1]; co = [GY] + [OR] * 6
for mode, (w, h, fs) in {"slide": (13, 5.6, 16), "paper": (7, 2.9, 7)}.items():
    f, ax = plt.subplots(1, 3, figsize=(w, h), sharey=True); z = fs / 16
    a = ax[0]; a.barh(y, [T1.precision[r[1]] / T1.base_rate[r[1]] for r in RW], color=co, height=.62); a.set_xlim(0, 1.4); a.axvline(1, color="#444444", lw=1 * z, ls="--"); a.set_xlabel("Precision / base rate", fontsize=fs); a.set_yticks(y, [r[0] for r in RW])
    a = ax[1]; v = np.array([T1.observed_over_swap[r[1]] for r in RW]); a.scatter(v, y, s=110 * z ** 2, c=co, zorder=3); a.axvline(1, color="#444444", lw=1 * z, ls="--"); a.set_xlim(.98, 1.02); a.set_xticks([.98, 1, 1.02]); a.set_xlabel("Targets hit, real /\nswapped between TFs", fontsize=fs)
    a = ax[2]
    for q, r, c in zip(y, RW, co): t = T2.loc[r[2]]; a.plot([t.lo, t.hi], [q, q], color="#C9C9C9", lw=7 * z, solid_capstyle="butt", zorder=1); a.plot([t.median_rho_others] * 2, [q - .2, q + .2], color="#6E6E6E", lw=1.8 * z, zorder=2); a.scatter(t.median_rho_own, q, s=110 * z ** 2, c=c, zorder=3)
    a.set_xlim(-.02, .02); a.set_xticks([-.02, 0, .02]); a.set_xlabel("Score against response,\nmedian rho", fontsize=fs)
    H = [plt.Line2D([], [], marker="o", ls="", color=OR, ms=9 * z, label="Own TF"), plt.Line2D([], [], color="#C9C9C9", lw=7 * z, label="Other TFs")]; a.legend(handles=H, frameon=False, fontsize=fs * .85, loc="lower center", bbox_to_anchor=(.42, 1), ncol=2, columnspacing=.8, handletextpad=.4, handlelength=1.2)
    for a in ax: a.tick_params(labelsize=fs * .9, width=.8 * z, length=4 * z); [s.set_linewidth(.8 * z) for s in a.spines.values()]
    f.tight_layout(w_pad=2 * z); [f.savefig(f"{B}/plots/tf_abc_summary_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
print("done")
