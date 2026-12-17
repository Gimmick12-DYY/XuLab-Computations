# m84 (SPEC.md, "Binding x histone marks"), step 3: per-TF precision and recall of the four versions, and the repressive TFs (linked genes up / down against random genes).
import sys, os, glob, re; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; [fm.fontManager.addfont(p) for p in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf")]; plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})
R = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; H = f"{R}/out/histone_variants"; P = f"{R}/plots/histone_activity_variants"; os.makedirs(P, exist_ok=True); D = pd.read_csv(f"{H}/per_tf.tsv", sep="\t"); U = pd.read_csv(f"{H}/up_down.tsv", sep="\t")
C = {"Binding-BC": "#D98C1F", "Binding x H3K27ac": "#C27BA0", "Binding x H3K27me3": "#6B4C9A", "Binding x both marks": "#5B3A29"}; N = [n for n in C if (D.model == n).any()]; W = D.pivot(index="TF", columns="model"); od = W["precision_pct"]["Binding-BC"][W["list_genes"]["Binding-BC"] >= 50].sort_values(ascending=False).index; x = np.arange(len(od)); w = .84 / len(N)
f, A = plt.subplots(2, 1, figsize=(19, 7.4), sharex=True)
for a, k, l in ((A[0], "precision_pct", "Precision (%)"), (A[1], "recall_pct", "Recall (%)")):
    for j, n in enumerate(N): v = W[k][n].loc[od].where(W["list_genes"][n].loc[od] >= 50); a.bar(x + (j - (len(N) - 1) / 2) * w, v, w, color=C[n], label=n, lw=0)
    a.set_ylabel(l, fontsize=13); a.margins(x=.006); a.tick_params(axis="y", labelsize=11)
A[1].set_xticks(x); A[1].set_xticklabels(od, rotation=90, fontsize=10); A[0].legend(frameon=False, ncol=len(N), fontsize=12, loc="upper right"); f.tight_layout(); f.savefig(f"{P}/per_tf_precision_recall_histone_variants.png", dpi=250); plt.close(f)
T = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; f, A = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw=dict(width_ratios=(7, 1.5))); rg = lambda s: [float(v) for v in re.match(r"([\d.]+) \(([\d.]+)-([\d.]+)\)", s).groups()]
for a, g in ((A[0], T), (A[1], ["pooled"])):
    for i, t in enumerate(g):
        for j, n in enumerate(N):
            q = U[(U.TF == t) & (U.model == n)]
            if not len(q): continue
            q = q.iloc[0]; p = i + (j - (len(N) - 1) / 2) * w
            for s_, o, r in ((1, q.up, rg(q.random_up)), (-1, q.down, rg(q.random_down))): a.bar(p, s_ * o, w * .9, color=C[n], alpha=1 if s_ > 0 else .55, lw=0); a.plot([p, p], [s_ * r[1], s_ * r[2]], color="#9A9A9A", lw=1.6, solid_capstyle="butt"); a.plot(p, s_ * r[0], "o", ms=3.6, color="white", mec="#6E6E6E", mew=1)
    a.axhline(0, color="black", lw=.8); a.set_xticks(range(len(g))); a.set_xticklabels([t if t != "pooled" else "All 7 TFs" for t in g], fontsize=12); a.yaxis.set_major_formatter(lambda v, _: f"{abs(v):g}"); a.tick_params(axis="y", labelsize=11); m = max(map(abs, a.get_ylim())) * 1.04; a.set_ylim(-m, m)
A[0].set_ylabel("Responding linked genes\ndown          up", fontsize=12)
h = [plt.Rectangle((0, 0), 1, 1, color=C[n]) for n in N] + [plt.Line2D([], [], color="#9A9A9A", lw=1.6, marker="o", ms=4, mfc="white", mec="#6E6E6E")]; f.legend(h, N + ["random genes"], frameon=False, ncol=len(h), fontsize=11, loc="upper center"); f.tight_layout(rect=(0, 0, 1, .93)); f.savefig(f"{P}/repressive_tfs_up_down.png", dpi=250); print("done", N)
