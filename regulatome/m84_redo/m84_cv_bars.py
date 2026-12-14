# m84 (SPEC.md), step 4: CV of fold change across genes, linked beside random genes, one pair of bars per TF. Reads the saved workbook.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; PL = f"{R}/plots/own_top1000/cv"; T = pd.read_excel(f"{R}/out/own_top1000/cv/cv_before_after_top1000.xlsx", sheet_name="per_TF"); M = "CV of fold change"; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
for s, f_ in (("Own binding, top 1,000", "own_top1000"), ("Current ABC, top 1,000", "current_top1000")):
    q = T[(T.setting == s) & T[f"{M} L"].notna()].sort_values(f"{M} L", ascending=False, kind="stable"); y = np.arange(len(q)); r = q[f"{M} R"]
    for m, (w, h, fs, ft) in {"slide": (20, 6.2, 18, 12), "paper": (7.2, 2.5, 7, 4.8)}.items():
        f, x = plt.subplots(figsize=(w, h)); z = fs / 18; x.bar(y - .2, q[f"{M} L"], .4, color="#D98C1F", lw=0, label="Linked genes"); x.bar(y + .2, r, .4, color="#9A9A9A", lw=0, label="Random genes"); x.errorbar(y + .2, r, yerr=[r - q[f"{M} R lo"], q[f"{M} R hi"] - r], fmt="none", ecolor="#444444", elinewidth=1 * z)
        x.set_xticks(y, q.TF, rotation=90, fontsize=ft); x.set_xlim(-.7, len(q) - .3); x.set_ylabel("CV of fold change across genes", fontsize=fs); x.tick_params(axis="y", labelsize=fs * .85, width=.8 * z, length=4 * z); x.tick_params(axis="x", length=0); [v.set_linewidth(.8 * z) for v in x.spines.values()]; x.legend(frameon=False, fontsize=fs * .9, loc="upper right"); f.tight_layout()
        for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/cv_linked_vs_random_per_tf_{f_}_{m}.{e}", dpi=200 if m == "slide" else 600)
        plt.close(f)
    print("@@", s, len(q), "TFs; linked higher", int((q[f"{M} L"] > r).sum()), "p below .05", int((q[f"{M} p"] < .05).sum()), "below the 2.5 % of the draws", int((q[f"{M} L"] < q[f"{M} R lo"]).sum())); print("\n".join(f"{t.TF}; {a:.4f}; {b:.4f} ({c:.4f}-{d:.4f}); {p:.3f}" for t, a, b, c, d, p in zip(q.itertuples(), q[f"{M} L"], r, q[f"{M} R lo"], q[f"{M} R hi"], q[f"{M} p"])))
print("done")
