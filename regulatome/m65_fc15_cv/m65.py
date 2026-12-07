# m65 (SPEC.md): Stage 1 ABC Regulome vs Perturb-seq at the 50% rule; before/after plots; CV of the ABC list vs matched random genes.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s2 = open(f"{R}/m64_stage2_ml/m64_features.py").read(); exec(s2[:s2.index("# R: external")])  # TFS, UG, OK, AZ, Z, ex, dec, LINK
O = f"{R}/m65_fc15_cv/out"; import os; os.makedirs(O, exist_ok=True)
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "svg.fonttype": "none", "font.size": 7})
F = np.load(f"{R}/m50_stage1_log2fc/out/unit_mean_cp10k.npz", allow_pickle=True); units = F["units"].astype(str); g_ = F["genes"].astype(str)
gix = pd.Series(np.arange(len(g_)), index=g_); gix = gix[~gix.index.duplicated(keep="last")]; cols = gix.reindex(UG).values; mc = ~np.isnan(cols); ci = cols[mc].astype(int)
ALIAS = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}
D, KD, NT_ = {}, {}, {}
for k, u in enumerate(units):
    t = ALIAS.get(u.split("|")[0], u.split("|")[0]); a = np.full(len(UG), np.nan); kd_ = a.copy(); nt_ = a.copy()
    kd_[mc] = F["kd_cp10k"][k][ci]; nt_[mc] = F["ntc_cp10k"][k][ci]; a[mc] = np.log2((kd_[mc] + .1) / (nt_[mc] + .1))
    D.setdefault(t, []).append(a); KD.setdefault(t, []).append(kd_); NT_.setdefault(t, []).append(nt_)
L1 = np.vstack([np.mean(D[t], 0) for t in TFS]); L1[~OK] = np.nan
AFT = np.vstack([np.mean(KD[t], 0) for t in TFS]); BEF = np.vstack([np.mean(NT_[t], 0) for t in TFS])
assert np.isfinite(L1[OK]).all(); DEC = dec(ex); U, DN = np.log2(1.5), -1.0
# ---- rule comparison ----
rules = {"50% (>=1.5x up, <=0.5x down)": (L1 >= U, L1 <= DN), "FC 2 (|log2FC| >= 1)": (L1 >= 1, L1 <= -1), "|z| >= 2 (Stage 1 label)": (Z >= 2, Z <= -2)}
rows = []
for nm, (up, dn) in rules.items():
    for dname, P in (("all", up | dn), ("up", up), ("down", dn)):
        P = P & OK; Lk = LINK & OK; both = int((P & Lk).sum()); links = int(Lk.sum())
        chance = float(sum(Lk[i].sum() * P[i].sum() / OK[i].sum() for i in range(len(TFS))) / links)
        rows.append(dict(rule=nm, direction=dname, positives=int(P.sum()), positives_per_TF_median=float(np.median(P.sum(1))), links=links, in_both=both,
                         recall=both / max(P.sum(), 1), precision=both / links, chance_precision=chance, precision_over_chance=both / links / chance))
RT = pd.DataFrame(rows); print(RT.round(4).to_string(), flush=True)
# ---- CV ----
rng = np.random.default_rng(20261207); NDRAW = 1000
def cvs(i, g):
    fc = 2 ** L1[i, g]; return fc.std(ddof=1) / fc.mean(), L1[i, g].std(ddof=1), float(np.mean((L1[i, g] >= U) | (L1[i, g] <= DN)))
per, keep_draw = [], {}
for i, t in enumerate(TFS):
    G = np.flatnonzero(LINK[i] & OK[i])
    if len(G) < 20:
        per.append(dict(TF=t, linked_genes=len(G), note="< 20 linked genes")); continue
    pool = np.flatnonzero(~LINK[i] & OK[i]); obs = cvs(i, G)
    need = pd.Series(DEC[G]).value_counts(); bydec = {d: pool[DEC[pool] == d] for d in need.index}
    M, Un = [], []
    for k in range(NDRAW):
        dr = np.concatenate([rng.choice(bydec[d], min(n, len(bydec[d])), replace=False) for d, n in need.items()])
        M.append(cvs(i, dr)); Un.append(cvs(i, rng.choice(pool, min(len(G), len(pool)), replace=False)))
        if k == 0: keep_draw[t] = dr
    M, Un = np.array(M), np.array(Un)
    per.append(dict(TF=t, linked_genes=len(G), random_set_size=len(keep_draw[t]), non_linked_pool=len(pool), cv_abc=obs[0], cv_random_mean=M[:, 0].mean(), cv_random_median=np.median(M[:, 0]), cv_ratio=obs[0] / M[:, 0].mean(),
                    p_cv=(1 + (M[:, 0] >= obs[0]).sum()) / (NDRAW + 1), sd_log2fc_abc=obs[1], sd_log2fc_random_mean=M[:, 1].mean(), p_sd=(1 + (M[:, 1] >= obs[1]).sum()) / (NDRAW + 1),
                    share_50pct_abc=obs[2], share_50pct_random_mean=M[:, 2].mean(), p_share=(1 + (M[:, 2] >= obs[2]).sum()) / (NDRAW + 1),
                    cv_random_unmatched_mean=Un[:, 0].mean(), p_cv_unmatched=(1 + (Un[:, 0] >= obs[0]).sum()) / (NDRAW + 1)))
PT = pd.DataFrame(per); V = PT.dropna(subset=["cv_abc"])
summ = []
for a, b, lab in (("cv_abc", "cv_random_mean", "CV of fold change"), ("sd_log2fc_abc", "sd_log2fc_random_mean", "SD of log2FC"), ("share_50pct_abc", "share_50pct_random_mean", "share of genes meeting the 50% rule"),
                  ("cv_abc", "cv_random_unmatched_mean", "CV, unmatched random")):
    w = wilcoxon(V[a], V[b], alternative="greater")
    summ.append(dict(measure=lab, TFs=len(V), TFs_ABC_higher=int((V[a] > V[b]).sum()), median_ratio=float(np.median(V[a] / V[b])), wilcoxon_p_one_sided=float(w.pvalue)))
ST = pd.DataFrame(summ); ST["TFs_p_lt_0.05 (per-TF draw p)"] = [int((V.p_cv < .05).sum()), int((V.p_sd < .05).sum()), int((V.p_share < .05).sum()), int((V.p_cv_unmatched < .05).sum())]
print(ST.round(4).to_string(), "\n", PT.round(3).to_string(), flush=True)
MAC = f"{O}/stage1_50pct_cv.xlsx"
with pd.ExcelWriter(MAC) as xw:
    pd.DataFrame({"note": open(f"{R}/m65_fc15_cv/SPEC.md").read().split("\n")}).to_excel(xw, "README", index=False)
    ST.to_excel(xw, "CV_summary", index=False); PT.to_excel(xw, "per_TF_CV", index=False); RT.to_excel(xw, "rule_comparison", index=False)
# ---- plots ----
def panel(ax, i, g, ttl):
    b, a = np.log2(BEF[i, g] + .1), np.log2(AFT[i, g] + .1); l = L1[i, g]
    col = np.where(l >= U, "#B2182B", np.where(l <= DN, "#2166AC", "#BDBDBD"))
    for k in np.argsort(np.abs(l)):
        ax.plot([0, 1], [b[k], a[k]], color=col[k], lw=0.35 if col[k] == "#BDBDBD" else 0.6, alpha=0.5 if col[k] == "#BDBDBD" else 0.9, zorder=1 if col[k] == "#BDBDBD" else 2)
    ax.boxplot([b, a], positions=[-0.18, 1.18], widths=0.12, showfliers=False, medianprops=dict(color="k", lw=0.8), boxprops=dict(lw=0.6), whiskerprops=dict(lw=0.6), capprops=dict(lw=0.6))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Before\n(non-targeting)", "After\n(knockdown)"]); ax.set_xlim(-0.4, 1.4)
    fc = 2 ** l; nu, nd = int((l >= U).sum()), int((l <= DN).sum())
    ax.set_title(f"{ttl}\n{len(g)} genes; CV of fold change {fc.std(ddof=1) / fc.mean():.3f}\nup ≥1.5x: {nu}, down ≤0.5x: {nd}", fontsize=6.5)
    for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
def tf_fig(t):
    i = TFS.index(t); G = np.flatnonzero(LINK[i] & OK[i]); fig, axs = plt.subplots(1, 2, figsize=(4.6, 3.0), sharey=True)
    panel(axs[0], i, G, f"{t}: Stage 1 ABC targets"); panel(axs[1], i, keep_draw[t], f"{t}: random genes (expression-matched)")
    axs[0].set_ylabel("Expression, log2(CP10k + 0.1)"); fig.tight_layout(); return fig
for ext in ("pdf", "png", "svg"):
    f = tf_fig("NRF1"); f.savefig(f"{O}/before_after_NRF1.{ext}", dpi=300); plt.close(f)
with PdfPages(f"{O}/before_after_all_TFs.pdf") as pp:
    for t in V.TF:
        f = tf_fig(t); pp.savefig(f); plt.close(f)
fig, ax = plt.subplots(figsize=(3.2, 3.0)); lo = min(V.cv_random_mean.min(), V.cv_abc.min()) * 0.9; hi = max(V.cv_random_mean.max(), V.cv_abc.max()) * 1.1
ax.scatter(V.cv_random_mean, V.cv_abc, s=8, c=np.where(V.p_cv < .05, "#B2182B", "#636363"), lw=0); ax.plot([lo, hi], [lo, hi], color="#9E9E9E", lw=0.6, ls="--")
for _, r in V.iterrows():
    if r.p_cv < .05 or r.TF == "NRF1": ax.text(r.cv_random_mean, r.cv_abc, r.TF, fontsize=4.5)
ax.set_xlabel("CV of fold change, random genes (mean of 1,000 matched draws)"); ax.set_ylabel("CV of fold change, Stage 1 ABC targets")
s0 = ST.iloc[0]; ax.set_title(f"{int(s0.TFs_ABC_higher)} of {int(s0.TFs)} TFs above the diagonal; Wilcoxon p = {s0.wilcoxon_p_one_sided:.2g}\nred: per-TF p < 0.05", fontsize=6.5)
for s_ in ("top", "right"): ax.spines[s_].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png", "svg"): fig.savefig(f"{O}/cv_abc_vs_random.{ext}", dpi=300)
print("done", flush=True)
