"""S1D split into three figures: (1) pairs per TF with loop-supported share + per-TF null distribution,
(2) cliques per TF stacked by loop-edge coverage, (3) RBBP4 permutation distributions."""
import glob
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
plt.rcParams.update({"font.size": 11, "svg.fonttype": "none"})
T = pd.read_csv("s1d_per_tf_null.tsv", sep="\t").set_index("tf")
null = {tf: np.vstack([np.load(f)["null"] for f in sorted(glob.glob(f"null/{tf}_*.npz"))]) for tf in T.index}
# ---------- (1) pairs ----------
W = T[T.pairs >= 500].sort_values("pairs")
y = np.arange(len(W))
fig = plt.figure(figsize=(14, 0.27 * len(W) + 1.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1.5, 1], wspace=0.05)
a = fig.add_subplot(gs[0]); b = fig.add_subplot(gs[1], sharey=a)
sup = (W.pair_obs * W.pairs).round()
a.barh(y, W.pairs, color="#D5D5D5", height=0.75, label="pairs >25 kb")
a.barh(y, sup, color="#2E7D6B", height=0.75, label="… on a 0.7 Hi-C loop (±30 kb)")
a.set_xscale("log")
for i, (n, o) in enumerate(zip(W.pairs, W.pair_obs)):
    a.text(n * 1.08, i, f"{100 * o:.1f}%", va="center", fontsize=8.5, color="#333")
a.set_yticks(y); a.set_yticklabels(W.index, fontsize=9.5); a.set_xlabel("co-binding pairs >25 kb (log scale)")
a.set_xlim(right=W.pairs.max() * 3)
a.legend(loc="lower right", frameon=False, fontsize=9.5)
a.set_title("Pairs with Hi-C loop support", loc="left", fontsize=12)
x0, x1 = 12, max(W.pair_obs.max() * 100 + 1.5, 28)
for i, tf in enumerate(W.index):
    v = null[tf][:, 0] * 100
    lo, q1, md, q3, hi = np.percentile(v, [2.5, 25, 50, 75, 97.5])
    b.plot([lo, hi], [i, i], color="#8C8C8C", lw=1.2, solid_capstyle="butt")
    b.add_patch(plt.Rectangle((q1, i - 0.28), q3 - q1, 0.56, color="#BDBDBD", lw=0))
    b.plot([md, md], [i - 0.28, i + 0.28], color="#555", lw=1.2)
    b.plot([md, W.pair_obs[tf] * 100], [i, i], color="#E6B0AA", lw=1, zorder=1)
    b.scatter([W.pair_obs[tf] * 100], [i], s=26, color="#C0392B", zorder=3)
b.scatter([], [], s=26, color="#C0392B", label="observed")
b.add_patch(plt.Rectangle((0, 0), 0, 0, color="#BDBDBD", label="own shuffle null: box = IQR, line = median, whiskers = 95%"))
b.legend(loc="lower center", bbox_to_anchor=(0.5, -0.11), ncol=2, frameon=False, fontsize=9)
b.set_xlim(x0, x1)
b.set_xlabel("% of pairs on a loop")
b.set_title("Observed vs own null (10,000 shuffles)", loc="left", fontsize=12)
b.xaxis.grid(True, color="#EEE"); b.set_axisbelow(True)
b.tick_params(axis="y", left=False, labelleft=False)
for ax in (a, b):
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
b.spines["left"].set_visible(False)
a.set_ylim(-0.7, len(W) - 0.3)
fig.text(0.99, -0.045, f"TFs with ≥500 pairs; same-chromosome shuffles keep each pair's spacing; all {len(W)} TFs BH q < 0.05", ha="right", fontsize=9, color="#555")
fig.savefig("figD1_pairs_loop_support.png", dpi=200, bbox_inches="tight", facecolor="white"); fig.savefig("figD1_pairs_loop_support.svg", bbox_inches="tight", facecolor="white"); plt.close(fig)
# ---------- (2) cliques ----------
C = pd.read_csv("clique_loop_coverage.tsv", sep="\t")
labs = ["no loop edge", ">0–25%", "25–50%", "50–75%", "75–<100%", "100% (all edges)"]
cols = ["#D5D5D5", "#C6DBEF", "#9ECAE1", "#4292C6", "#2171B5", "#08306B"]
cv = C.coverage
C["stratum"] = np.select([C.loop_edges == 0, cv <= .25, cv <= .5, cv <= .75, cv < 1], labs[:5], labs[5])
P = C.groupby(["tf", "stratum"]).size().unstack(fill_value=0).reindex(columns=labs, fill_value=0)
P = P[P.sum(1) >= 20]; P = P.loc[P.sum(1).sort_values().index]
cap = 2500
fig, ax = plt.subplots(figsize=(11, 0.27 * len(P) + 1.8))
y = np.arange(len(P)); left = np.zeros(len(P))
scale = np.minimum(1.0, cap / P.sum(1).values)      # bars longer than the axis are shrunk to it (marked //), keeping proportions
for l, c in zip(labs, cols):
    v = P[l].values.astype(float) * scale; ax.barh(y, v, left=left, color=c, height=0.75, label=l); left += v
tot = P.sum(1).values; sup = tot - P[labs[0]].values
for i, (t, s_) in enumerate(zip(tot, sup)):
    if t > cap:
        ax.text(cap * 1.005, i, f"// {t:,} ({100 * s_ / t:.0f}% with a loop edge)", va="center", fontsize=8.5)
    else:
        ax.text(t + 20, i, f"{100 * s_ / t:.0f}%", va="center", fontsize=8.5, color="#333")
ax.set_xlim(0, cap * 1.32); ax.set_yticks(y); ax.set_yticklabels(P.index, fontsize=9.5)
ax.set_xlabel("cliques (with ≥1 edge >25 kb)"); ax.legend(title="share of clique edges on a 0.7 loop", loc="lower right", frameon=False, fontsize=9, title_fontsize=9.5)
ax.set_title("Cliques by Hi-C loop-edge coverage (% = cliques with ≥1 loop edge)", loc="left", fontsize=12)
for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.savefig("figD2_cliques_loop_coverage.png", dpi=200, bbox_inches="tight", facecolor="white"); fig.savefig("figD2_cliques_loop_coverage.svg", bbox_inches="tight", facecolor="white"); plt.close(fig)
P.assign(total=P.sum(1)).to_csv("clique_loop_coverage_strata.tsv", sep="\t")
# ---------- (3) RBBP4 ----------
r = T.loc["RBBP4"]; nr = null["RBBP4"] * 100
fig, axs = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"wspace": 0.25})
for ax, k, nm, n in ((axs[0], 0, "pair", int(r.pairs)), (axs[1], 1, "edge", int(r.edges))):
    x = nr[:, k]; o = r[f"{nm}_obs"] * 100
    step = 100 / n
    ax.hist(x, bins=np.arange(x.min() - step / 2, x.max() + step, step) if nm == "edge" else 60, color="#9E9E9E")
    ax.axvline(o, color="#C0392B", lw=2.5)
    ax.axvline(np.median(x), color="#555", ls="--", lw=1)
    ax.text(o, ax.get_ylim()[1] * 0.92, f" observed {o:.1f}%", color="#C0392B", fontsize=11, ha="right" if o > x.max() else "left")
    ax.text(np.median(x) + 0.3, ax.get_ylim()[1] * 0.98, f"null median {np.median(x):.1f}%\n(95%: {np.percentile(x, 2.5):.1f}–{np.percentile(x, 97.5):.1f}%)", fontsize=9.5, ha="left", va="top", color="#333")
    ax.set_xlabel(f"% of {'pairs' if nm == 'pair' else 'clique edges'} >25 kb on a 0.7 loop")
    ax.set_ylabel("shuffles")
    ax.set_title(f"RBBP4 {'pairs' if nm == 'pair' else 'clique edges'} >25 kb (n = {n:,})\np < 1e-4: 0 of 10,000 shuffles ≥ observed", loc="left", fontsize=11.5)
    ax.set_xlim(min(x.min(), o) - 1, o + 2)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
fig.savefig("figD3_RBBP4_permutation.png", dpi=200, bbox_inches="tight", facecolor="white"); fig.savefig("figD3_RBBP4_permutation.svg", bbox_inches="tight", facecolor="white")
print(P.assign(total=P.sum(1)).loc[["RBBP4"]].to_string())
