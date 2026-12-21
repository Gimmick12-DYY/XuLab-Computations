# Matrix views of the existing B3/B4 outputs (no new Perturb-seq read): (1) direct-target list x KD matrix from diagonal_arm{1,2}.npz,
# (2) TF-pair KD-signature correlation (v3_pairs_arm{1,2}.tsv) vs best-of-five co-binding percentile. Palette C, 600 dpi, labels >= 12 pt.
import sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from scipy.stats import spearmanr
sys.path.insert(0, "/Users/dyy/Desktop/HEK293T-ATGTAG/palette"); import regulome_palette as rp
P = rp.use(); plt.rcParams.update({"font.size": 12, "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.labelsize": 12, "axes.titlesize": 12, "legend.fontsize": 12})
ALI = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; pn = lambda t: ALI.get(t, t)
J = "/Users/dyy/Desktop/HEK293T-ATGTAG/findings_slides/jie"
def rd(f):
    m = pd.read_csv(f, sep="\t", index_col=0); m.index = m.index.str.strip().str.upper(); m.columns = m.columns.str.strip().str.upper(); return m
PCT = [rd(f"{J}/data/corr_sets/pct_{s}.tsv") for s in ("all", "noquies", "tss")] + [rd(f"{J}/data/corr_sets_extra/pct_{s}.tsv") for s in ("enhancer_biv", "repressive")]
best = lambda a, b: max(float(m.loc[a, b]) for m in PCT)
out = []
for a in (1, 2):
    d = np.load(f"diagonal_arm{a}.npz", allow_pickle=True); M = d["M"]; t = [str(x) for x in d["tfs"]]; n = len(t)
    same = np.array([[pn(x) == pn(y) for y in t] for x in t]); off = np.where(same, np.nan, M); dg = np.diag(M)
    is_max = [dg[i] >= np.nanmax(off[i]) for i in range(n)]; above_med = [dg[i] > np.nanmedian(off[i]) for i in range(n)]; rank = [int(1 + np.sum(off[i][~np.isnan(off[i])] > dg[i])) for i in range(n)]
    out.append(f"arm{a}: {n} x {n}; own cell is row max (vs other panel TFs) {sum(is_max)}/{n}; above row median {sum(above_med)}/{n}; median rank of own cell {np.median(rank):.0f} of {n - 1}")
    v = np.nanpercentile(np.abs(M), 98); w = 0.16 * n + 3
    fig, ax = plt.subplots(figsize=(w, w)); im = ax.imshow(M, cmap=P.div_cmap(), vmin=-v, vmax=v, interpolation="nearest")
    for i in range(n): ax.add_patch(Rectangle((i - .5, i - .5), 1, 1, fill=False, ec=P.neutral.ink, lw=1.0))
    ax.set_xticks(range(n)); ax.set_xticklabels(t, rotation=90); ax.set_yticks(range(n)); ax.set_yticklabels(t)
    ax.set_xlabel("Knockdown of TF j"); ax.set_ylabel("Direct top-1,000 target list of TF i")
    ax.set_title(f"Arm {a}: mean |response| of TF i's targets under KD of TF j, minus matched random genes (diagonal outlined)")
    cb = fig.colorbar(im, ax=ax, shrink=.4); cb.set_label("Target-set score (|double-centred z|)")
    fig.savefig(f"kd_by_target_list_arm{a}.png", dpi=600, bbox_inches="tight"); plt.close(fig)
    V = pd.read_csv(f"v3_pairs_arm{a}.tsv", sep="\t"); V["cobind_best"] = [best(pn(x), pn(y)) for x, y in zip(V.a, V.b)]
    r, p = spearmanr(V["corr"], V.cobind_best); V["bin"] = pd.cut(V["corr"], 4); B = [g.cobind_best.values for _, g in V.groupby("bin", observed=False)]
    out.append(f"arm{a}: {len(V)} TF pairs; Spearman(KD-signature corr, best co-binding pct) = {r:.3f} (p {p:.2g}); bins {[str(b) for b in V.bin.cat.categories]} n {[len(b) for b in B]}; median pct {[round(float(np.median(b)), 3) if len(b) else None for b in B]}")
    fig, ax = plt.subplots(figsize=(7, 5)); pos = [i for i, b in enumerate(B) if len(b) > 1]
    vp = ax.violinplot([B[i] for i in pos], positions=pos, showmedians=True, widths=.8)
    for b in vp["bodies"]: b.set_facecolor(P.div[6]); b.set_edgecolor(P.neutral.dark); b.set_alpha(1)
    for k in ("cbars", "cmins", "cmaxes", "cmedians"): vp[k].set_color(P.neutral.ink)
    ax.set_xticks(range(len(B))); ax.set_xticklabels([f"{c.left:.2f} to {c.right:.2f}\nn = {len(b)}" for c, b in zip(V.bin.cat.categories, B)])
    ax.set_xlabel("KD-signature correlation between the two TFs (4 equal-width bins)"); ax.set_ylabel("Best-of-five co-binding percentile")
    ax.set_title(f"Arm {a}: Spearman {r:.2f} (p {p:.2g}), {len(V)} pairs"); fig.savefig(f"kdcorr_vs_cobinding_arm{a}.png", dpi=600, bbox_inches="tight"); plt.close(fig)
open("matrix_view_numbers.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
