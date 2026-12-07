# m65b (SPEC.md): add-on to m65_fc15_cv. Fold change 50 % table (literal and symmetric, with reference shares), per-gene CV between control and knockdown (second CV definition), before / after figure for the median-precision TF.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])  # CUR, OK, Z, AZ, LFC, FU, u_, mc, ci, AL, TFS, UG, NPK
assert int(CUR.sum()) == 183470; POSZ = OK & (AZ >= 2); assert int((CUR & POSZ).sum()) == 17820
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m65b_fc50_table"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
KD_, NC_ = {}, {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); b = np.full(NGn, np.nan); a[mc] = FU["kd_cp10k"][k][ci]; b[mc] = FU["ntc_cp10k"][k][ci]; KD_.setdefault(t, []).append(a); NC_.setdefault(t, []).append(b)
KD = np.vstack([np.mean(KD_[t], 0) for t in TFS]); NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); assert np.isfinite(KD[OK]).all() and np.isfinite(NC[OK]).all()
L2 = LFC  # mean over units of log2((KD + 0.1)/(NTC + 0.1)), 0 outside OK
up_i = OK & (L2 >= np.log2(1.5)); dn_i = OK & (L2 <= -1.0); dn_ii = OK & (L2 <= -np.log2(1.5))
DEF = {"fold change 50 %, (i) literal: up >= 1.5x or down <= 0.5x": (up_i, dn_i), "fold change 50 %, (ii) symmetric: up >= 1.5x or down <= 1/1.5x": (up_i, dn_ii)}
REF = {"|z| >= 2 (Stage 1 setting)": (POSZ & (Z > 0), POSZ & (Z < 0)), "fold >= 1.1 (either)": (OK & (L2 >= np.log2(1.1)), OK & (L2 <= -np.log2(1.1))), "fold >= 2 (either)": (OK & (L2 >= 1), OK & (L2 <= -1))}
L = CUR & OK; NL = L.sum()
def arow(rule, direction, T):
    n_ = T.sum(1); ib = int((L & T).sum())
    return {"Perturb-seq target rule": rule, "direction": direction, "targets (total)": int(T.sum()), "targets per TF (median)": float(np.median(n_)), "targets per TF (min-max)": f"{int(n_.min())}-{int(n_.max())}", "TFs with >= 10 targets": int((n_ >= 10).sum()),
            "our links": int(NL), "in both": ib, "precision %": 100 * ib / NL, "recall %": 100 * ib / max(T.sum(), 1)}
rows = []
for nm, (U, D) in list(DEF.items()) + list(REF.items()):
    rows += [arow(nm, "either", U | D), arow(nm, "up only", U), arow(nm, "down only", D)]
NP = OK.sum()
for nm, (U, D) in list(DEF.items()) + list(REF.items()):
    rows.append({"Perturb-seq target rule": nm, "direction": "reference: share of all TF x gene pairs that are targets (%)", "precision %": 100 * (U | D).sum() / NP})
rows.append({"Perturb-seq target rule": "Stage 1 links", "direction": "reference: share of all TF x gene pairs that are linked (%)", "precision %": 100 * NL / NP})
A = pd.DataFrame(rows); assert A[(A["Perturb-seq target rule"].str.startswith("|z|")) & (A.direction == "either")]["in both"].iloc[0] == 17820
PT = pd.DataFrame({"TF": TFS, "peaks (q <= 0.05)": NPK, "our linked genes": L.sum(1)})
for nm, (U, D) in list(DEF.items()) + list(REF.items()):
    T = U | D; ib = (L & T).sum(1); sh = nm.split(":")[0] if nm.startswith("fold change 50") else nm
    PT[f"{sh}: targets"] = T.sum(1); PT[f"{sh}: in both"] = ib; PT[f"{sh}: precision %"] = np.where(L.sum(1) > 0, 100 * ib / np.maximum(L.sum(1), 1), np.nan); PT[f"{sh}: recall %"] = np.where(T.sum(1) > 0, 100 * ib / np.maximum(T.sum(1), 1), np.nan)
# example TFs (fixed rule)
WL = np.flatnonzero(L.sum(1) > 0); assert len(WL) == 56
prec = (L & POSZ).sum(1) / np.maximum(L.sum(1), 1) * 100; med = np.median(prec[WL]); cand = sorted(WL, key=lambda i: (abs(prec[i] - med), TFS[i])); EX = ["NRF1", TFS[cand[0]]]
print("median Stage 1 precision", round(med, 3), "-> example TF", EX[1], round(prec[cand[0]], 3), flush=True)
# CV metrics
def metr(i, g):
    a, b = NC[i, g], KD[i, g]; cv = np.abs(a - b) / np.sqrt(2) / ((a + b) / 2); l = L2[i, g]
    return np.array([np.median(cv), np.mean(cv), np.median(np.abs(l)), np.mean((l >= np.log2(1.5)) | (l <= -1)), np.mean((l >= np.log2(1.5)) | (l <= -np.log2(1.5))), np.mean(np.abs(l) >= np.log2(1.1))])
MN = ["median per-gene CV", "mean per-gene CV", "median |log2 fold change|", "share >= 50 % (i)", "share >= 50 % (ii)", "share >= 1.1x"]
ND = 1000; DRAW0 = {}; CVR = []; POOL = {"linked": [], "matched": [[] for _ in range(ND)], "plain": [[] for _ in range(ND)]}
def pooled(i, g):
    a, b = NC[i, g], KD[i, g]; return np.column_stack([np.abs(a - b) / np.sqrt(2) / ((a + b) / 2), L2[i, g]])
for i in WL:
    ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(L[i]); nl = np.setdiff1d(ok, lk); rng = np.random.default_rng(20261207 + int(i))
    dec = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values; dg = np.full(NGn, -1); dg[ok] = dec
    need = pd.Series(dg[lk]).value_counts(); pools = {d: nl[dg[nl] == d] for d in need.index}
    mm = np.zeros((ND, 6)); pm = np.zeros((ND, 6))
    for k in range(ND):
        g = np.concatenate([rng.choice(pools[d], size=min(c, len(pools[d])), replace=False) for d, c in need.items()])
        if k == 0: DRAW0[TFS[i]] = g
        gp = rng.choice(nl, size=min(len(lk), len(nl)), replace=False); mm[k] = metr(i, g); pm[k] = metr(i, gp); POOL["matched"][k].append(pooled(i, g)); POOL["plain"][k].append(pooled(i, gp))
    lv = metr(i, lk); POOL["linked"].append(pooled(i, lk))
    for j, m in enumerate(MN):
        CVR.append({"TF": TFS[i], "genes per set": len(lk), "measure": m, "ABC-linked genes": lv[j], "matched random, draw 0 (plotted)": metr(i, DRAW0[TFS[i]])[j],
                    "matched random, mean of 1,000": mm[:, j].mean(), "matched random, 2.5-97.5 %": f"{np.percentile(mm[:, j], 2.5):.4f}-{np.percentile(mm[:, j], 97.5):.4f}", "matched random, min-max": f"{mm[:, j].min():.4f}-{mm[:, j].max():.4f}", "matched: share of draws below linked": float((mm[:, j] < lv[j]).mean()),
                    "plain random, mean of 1,000": pm[:, j].mean(), "plain random, 2.5-97.5 %": f"{np.percentile(pm[:, j], 2.5):.4f}-{np.percentile(pm[:, j], 97.5):.4f}", "plain: share of draws below linked": float((pm[:, j] < lv[j]).mean())})
    print(TFS[i], len(lk), flush=True)
def pm_(X):
    cv, l = X[:, 0], X[:, 1]; return np.array([np.median(cv), np.mean(cv), np.median(np.abs(l)), np.mean((l >= np.log2(1.5)) | (l <= -1)), np.mean((l >= np.log2(1.5)) | (l <= -np.log2(1.5))), np.mean(np.abs(l) >= np.log2(1.1))])
lvP = pm_(np.vstack(POOL["linked"])); mmP = np.array([pm_(np.vstack(x)) for x in POOL["matched"]]); pmP = np.array([pm_(np.vstack(x)) for x in POOL["plain"]]); d0 = pm_(np.vstack([pooled(i, DRAW0[TFS[i]]) for i in WL]))
for j, m in enumerate(MN):
    CVR.insert(j, {"TF": "pooled (56 TFs)", "genes per set": int(NL), "measure": m, "ABC-linked genes": lvP[j], "matched random, draw 0 (plotted)": d0[j], "matched random, mean of 1,000": mmP[:, j].mean(), "matched random, 2.5-97.5 %": f"{np.percentile(mmP[:, j], 2.5):.4f}-{np.percentile(mmP[:, j], 97.5):.4f}",
                   "matched random, min-max": f"{mmP[:, j].min():.4f}-{mmP[:, j].max():.4f}", "matched: share of draws below linked": float((mmP[:, j] < lvP[j]).mean()), "plain random, mean of 1,000": pmP[:, j].mean(), "plain random, 2.5-97.5 %": f"{np.percentile(pmP[:, j], 2.5):.4f}-{np.percentile(pmP[:, j], 97.5):.4f}", "plain: share of draws below linked": float((pmP[:, j] < lvP[j]).mean())})
CV = pd.DataFrame(CVR)
# figures
UPC, DNC = "#C8553D", "#3B6FB6"
def panel(ax, i, g, title, sl, Pp):
    a = np.log2(NC[i, g] + 1); b = np.log2(KD[i, g] + 1); l = L2[i, g]; up = l >= np.log2(1.5); dn = l <= -1; gr = ~(up | dn)
    for m, c, al, lw in ((gr, Pp.neutral.mid, 0.12, 0.5 if sl else 0.25), (up, UPC, 0.8, 0.9 if sl else 0.4), (dn, DNC, 0.8, 0.9 if sl else 0.4)):
        if m.sum(): ax.plot(np.vstack([np.zeros(m.sum()), np.ones(m.sum())]), np.vstack([a[m], b[m]]), color=c, alpha=al, lw=lw)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["control", "knockdown"]); ax.set_xlim(-0.25, 1.25); ax.set_title(title, loc="center")
def fig_tf(i, mode):
    Pp = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.linewidth": 0.9})
    fig, axs = plt.subplots(1, 2, figsize=(10, 5.8) if sl else (4.6, 2.8), sharey=True); fig.subplots_adjust(left=0.1, right=0.98, bottom=0.1, top=0.9, wspace=0.12)
    lk = np.flatnonzero(L[i]); rg = DRAW0[TFS[i]]
    panel(axs[0], i, lk, f"ABC-linked genes (n = {len(lk):,})", sl, Pp); panel(axs[1], i, rg, f"random genes, same expression (n = {len(rg):,})", sl, Pp)
    axs[0].set_ylabel("mean expression, log2(CP10k + 1)"); return fig
for t in EX[1:]:
    i = int(np.flatnonzero(TFS == t)[0]) if isinstance(TFS, np.ndarray) else TFS.index(t)
    for mode in ("slide", "paper"):
        f = fig_tf(i, mode)
        for ext in ("png", "pdf", "svg"): f.savefig(f"{PL}/before_after_cvpair_{t}_{mode}.{ext}", dpi=300 if mode == "slide" else 600)
        plt.close(f)
NOTES = ["Stage 1 links: lab MACS2 peaks q <= 0.05, promoter + ABC + 10 kb; 63 TFs (56 with links), 11,228 genes, own gene removed. Precision = in both / our links (183,470); recall = in both / targets.",
         "Expression: mean CP10k in the TF's top-25 % sgRNA cells (knockdown) and GEM-weighted mean CP10k of non-targeting cells of the same lanes (control), m50; fold change = (KD + 0.1)/(control + 0.1), log2 averaged over the TF's units.",
         "Fold change 50 %: (i) literal: up >= 1.5x or down <= 0.5x; (ii) symmetric: up >= 1.5x or down <= 1/1.5x (0.667x).",
         "Per-gene CV between conditions = SD / mean of (control CP10k, knockdown CP10k), SD with ddof 1. This is a second CV definition; m65_fc15_cv defines CV across a TF's genes (SD / mean of the fold change).",
         "Matched random: genes not in the TF's list, same number per control-expression decile (deciles of that TF's control CP10k over its universe); plain random: genes not in the list drawn uniformly. 1,000 draws per TF, numpy default_rng(20261207 + TF index); draw 0 is the set plotted. Pooled = genes of all 56 TFs together.",
         f"Example TF fixed in SPEC.md (NRF1 is drawn by m65_fc15_cv): the TF with the median Stage 1 precision among the 56 TFs with links ({EX[1]}, {prec[list(TFS).index(EX[1])]:.2f} %; median {med:.2f} %)."]
X = f"{O}/stage1_fc50_table_cv_between_conditions.xlsx"
with pd.ExcelWriter(X) as w:
    A.to_excel(w, sheet_name="fc50_summary", index=False); PT.to_excel(w, sheet_name="per_TF", index=False); CV.to_excel(w, sheet_name="before_after_cv", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 200)
print(A.round(2).to_string(index=False)); print(CV[CV.TF.isin(["pooled (56 TFs)"] + EX)].round(4).to_string(index=False)); print("done")
