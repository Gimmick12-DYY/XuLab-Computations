# m84 (SPEC.md) step 3: expression before / after knockdown, linked genes beside the same number of plain random genes (not on the list), 1,000 draws.
from m84_lib import *
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
PL = f"{P}/before_after"; os.makedirs(PL, exist_ok=True); os.makedirs(f"{W}/before_after", exist_ok=True); F = np.load(FEAT, allow_pickle=True); M = np.load(f"{R}/m83_cv_before_after/out/means_all_cells.npz", allow_pickle=True); TFS = F["tfs"].astype(str); assert (M["tfs"].astype(str) == TFS).all() and (M["genes"].astype(str) == F["genes"].astype(str)).all(); K, C = M["kd"], M["control"]; OK = F["OK"]; Z = np.nan_to_num(F["Z"]); L = (F["FA"][:, :, 0] > 0) & OK; UP, DN = OK & (Z >= 2), OK & (Z <= -2); NT = len(TFS); rows, G0 = [], {}
for i, t in enumerate(TFS):
    l = np.flatnonzero(L[i]); nl = np.flatnonzero(OK[i] & ~L[i]); n = min(len(l), len(nl)); rng = np.random.default_rng(20261214 + i)
    if n < 10: continue
    cut = n < len(l); d = [rng.choice(nl, n, replace=False) for _ in range(1000)]; s = np.array([100 * (UP[i, g] | DN[i, g]).mean() for g in d]); a = 100 * (UP[i, l] | DN[i, l]).mean(); G0[t] = d[int(np.argmin(np.abs(s - np.median(s))))]; rows.append(dict(TF=t, set=F["tf_set"][i], linked=len(l), random=n, linked_up=int(UP[i, l].sum()), linked_down=int(DN[i, l].sum()), linked_changed_pct=a, random_changed_pct=np.median(s), random_lo=np.percentile(s, 2.5), random_hi=np.percentile(s, 97.5), p=np.nan if cut else (1 + (s >= a).sum()) / 1001))
T = pd.DataFrame(rows); T["difference"] = T.linked_changed_pct - T.random_changed_pct; print(T.round(3).to_csv(sep="\t", index=False)); r = [dict(TFs=gn, n=len(q), linked_median=q.linked_changed_pct.median(), random_median=q.random_changed_pct.median(), higher=int((q.difference > 0).sum()), lower=int((q.difference < 0).sum()), median_difference=q.difference.median(), p_below_005=int((q.p < .05).sum()), p_tested=int(q.p.notna().sum())) for gn, q in (("all", T), ("development", T[T.set == "development"]), ("held out", T[T.set == "heldout"]))]; A = pd.DataFrame(r); print(A.round(3).to_string(index=False))
with pd.ExcelWriter(f"{W}/before_after/before_after.xlsx") as w: A.to_excel(w, sheet_name="summary", index=False); T.to_excel(w, sheet_name="per_TF", index=False)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); RED, BLU, GRY = "#C8553D", "#3B6FB6", "#9A9A9A"; med = T.iloc[(T.difference - T.difference.median()).abs().argsort(kind="stable")].TF.iloc[0]
def save(f, n, m): [f.savefig(f"{PL}/{n}_{m}.{e}", dpi=200 if m == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
for t in dict.fromkeys(["NRF1", "E4F1", "DNMT1", "CTCF", med]):
    if t not in G0: continue
    i = list(TFS).index(t); q = T[T.TF == t].iloc[0]
    for m, (w, h, fs) in {"slide": (12, 5.6, 17), "paper": (5, 2.4, 6.5)}.items():
        z = fs / 17; f, ax = plt.subplots(1, 3, figsize=(w, h), gridspec_kw=dict(width_ratios=[1, 1, .55])); ax[1].sharey(ax[0])
        for x, g, nm in ((ax[0], np.flatnonzero(L[i]), "Linked genes"), (ax[1], G0[t], "Random genes")):
            a, b = np.log2(C[i, g] + 1), np.log2(K[i, g] + 1); u, d = UP[i, g], DN[i, g]
            for k, c, al, lw, zo in ((~(u | d), GRY, .2, .5, 1), (d, BLU, .85, 1.2, 2), (u, RED, .85, 1.2, 3)):
                if k.any(): x.plot([[0] * k.sum(), [1] * k.sum()], [a[k], b[k]], color=c, alpha=al, lw=lw * z, zorder=zo, rasterized=True)
            x.set_xticks([0, 1], ["Control", "Knockdown"], fontsize=fs * .9); x.set_xlim(-.1, 1.1); x.set_title(f"{nm} ({len(g):,})", fontsize=fs)
        ax[0].set_ylabel("Expression, log2(CP10k + 1)", fontsize=fs); ax[1].tick_params(labelleft=False); g = G0[t]; v = [(100 * UP[i, s].mean(), 100 * DN[i, s].mean()) for s in (np.flatnonzero(L[i]), g)]
        for k, (u, d) in enumerate(v): ax[2].bar(k, d, .62, color=BLU, label="Down" if k == 0 else None); ax[2].bar(k, u, .62, bottom=d, color=RED, label="Up" if k == 0 else None)
        ax[2].errorbar(1, q.random_changed_pct, yerr=[[q.random_changed_pct - q.random_lo], [q.random_hi - q.random_changed_pct]], color="#1A1A1A", lw=1.2 * z, capsize=4 * z); ax[2].set_xticks([0, 1], ["Linked", "Random"], fontsize=fs * .9); ax[2].set_ylabel("Genes changed after knockdown (|z| ≥ 2), %", fontsize=fs * .85); ax[2].set_ylim(0, max(q.linked_changed_pct, q.random_hi) * 1.35); ax[2].legend(frameon=False, fontsize=fs * .85, loc="upper right", ncol=2, handlelength=1, columnspacing=.8)
        for x in ax: x.tick_params(axis="y", labelsize=fs * .85, width=.8 * z, length=4 * z); x.tick_params(axis="x", length=0); [s.set_linewidth(.8 * z) for s in x.spines.values()]
        f.tight_layout(); save(f, f"before_after_{t}", m)
q = T.sort_values("linked_changed_pct", ascending=False); y = np.arange(len(q))
for m, (w, h, fs, ft) in {"slide": (20, 5.6, 18, 12), "paper": (7.2, 2.3, 7, 4.8)}.items():
    f, x = plt.subplots(figsize=(w, h)); z = fs / 18; x.bar(y - .2, q.linked_changed_pct, .4, color="#D98C1F", label="Linked genes"); x.bar(y + .2, q.random_changed_pct, .4, color=GRY, label="Random genes"); x.set_xticks(y, q.TF, rotation=90, fontsize=ft); x.set_xlim(-.7, len(q) - .3); x.set_ylabel("Genes changed after\nknockdown (|z| ≥ 2), %", fontsize=fs); x.tick_params(axis="y", labelsize=fs * .85); x.tick_params(axis="x", length=0); x.legend(frameon=False, fontsize=fs * .9, loc="upper right"); f.tight_layout(); save(f, "linked_vs_random_per_tf", m)
print("done")
