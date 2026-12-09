# m67 (SPEC.md): distribution of knockdown fold change across all TF x gene pairs, to choose the target cutoff.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m67_fc_distribution"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
NC_ = {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); b = np.full(NGn, np.nan); b[mc] = FU["ntc_cp10k"][k][ci]; NC_.setdefault(t, []).append(b)
NC = np.vstack([np.mean(NC_[t], 0) for t in TFS])
L = CUR & OK; NL = int(L.sum()); NP = int(OK.sum()); l2 = LFC[OK]
print("TFs", len(TFS), "pairs", NP, "links", NL, flush=True)
CUTS = [1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0]
rows = []
def row(name, U, D):
    T = U | D; n_ = T.sum(1); ib = int((L & T).sum())
    return {"cutoff": name, "targets up": int(U.sum()), "targets down": int(D.sum()), "targets total": int(T.sum()), "share of all pairs %": 100 * T.sum() / NP,
            "per TF median": float(np.median(n_)), "per TF 25-75 %": f"{int(np.percentile(n_, 25))}-{int(np.percentile(n_, 75))}", "per TF min-max": f"{int(n_.min())}-{int(n_.max())}",
            "TFs with >= 10": int((n_ >= 10).sum()), "TFs with >= 100": int((n_ >= 100).sum()), "also |z| >= 2 %": 100 * (T & (AZ >= 2)).sum() / max(T.sum(), 1),
            "Stage 1 in both": ib, "precision %": 100 * ib / NL, "recall %": 100 * ib / max(T.sum(), 1)}
for c in CUTS:
    rows.append(row(f"symmetric {c}x", OK & (LFC >= np.log2(c)), OK & (LFC <= -np.log2(c))))
rows.append(row("literal 1.5x up / 0.5x down", OK & (LFC >= np.log2(1.5)), OK & (LFC <= -1)))
rows.append(row("|z| >= 2 (old benchmark)", OK & (AZ >= 2) & (Z > 0), OK & (AZ >= 2) & (Z < 0)))
T = pd.DataFrame(rows)
qs = [0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 0.999]
Q = pd.DataFrame({"quantile": qs, "log2 fold change": np.quantile(l2, qs), "fold change": 2 ** np.quantile(l2, qs)})
aq = [0.5, 0.9, 0.95, 0.99, 0.999]
QA = pd.DataFrame({"quantile of |log2FC|": aq, "|log2FC|": np.quantile(np.abs(l2), aq), "fold change": 2 ** np.quantile(np.abs(l2), aq)})
PTF = pd.DataFrame({"TF": TFS, "genes tested": OK.sum(1), "median |log2FC|": [np.median(np.abs(LFC[i, OK[i]])) for i in range(len(TFS))],
                    "99 % |log2FC|": [np.quantile(np.abs(LFC[i, OK[i]]), 0.99) for i in range(len(TFS))], "max |log2FC|": [np.abs(LFC[i, OK[i]]).max() for i in range(len(TFS))]})
for c in CUTS: PTF[f"targets {c}x"] = (OK & (np.abs(LFC) >= np.log2(c))).sum(1)
PTF["targets literal 1.5x"] = (OK & ((LFC >= np.log2(1.5)) | (LFC <= -1))).sum(1)
# expression deciles (per TF control expression)
dec = np.full(LFC.shape, -1)
for i in range(len(TFS)):
    ok = np.flatnonzero(OK[i]); dec[i, ok] = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values
E = []
for d in range(10):
    m = OK & (dec == d); a = np.abs(LFC[m])
    E.append({"control-expression decile": d + 1, "median control CP10k": float(np.median(NC[m])), "pairs": int(m.sum()), "median |log2FC|": np.median(a), "90 %": np.quantile(a, 0.9), "99 %": np.quantile(a, 0.99),
              "share >= 1.2x %": 100 * (a >= np.log2(1.2)).mean(), "share >= 1.5x %": 100 * (a >= np.log2(1.5)).mean()})
E = pd.DataFrame(E)
with pd.ExcelWriter(f"{O}/fold_change_distribution.xlsx") as w:
    pd.DataFrame({"README": ["All TF x gene pairs that pass the expression filter (OK mask, same as Stage 1 benchmark).", "log2 fold change = mean over knockdown units of log2((KD CP10k + 0.1) / (control CP10k + 0.1)).",
                  "symmetric c: up >= c or down <= 1/c. literal: up >= 1.5x or down <= 0.5x.", "precision = in both / 183,470 Stage 1 links; recall = in both / targets.", f"{len(TFS)} TFs, {NP:,} pairs."]}).to_excel(w, "README", index=False)
    T.to_excel(w, "per_cutoff", index=False); Q.to_excel(w, "quantiles", index=False); QA.to_excel(w, "abs_quantiles", index=False); E.to_excel(w, "by_expression", index=False); PTF.to_excel(w, "per_TF", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(T.round(3).to_string(index=False)); print(Q.round(4).to_string(index=False)); print(QA.round(4).to_string(index=False)); print(E.round(3).to_string(index=False))
print(PTF[["median |log2FC|", "99 % |log2FC|", "max |log2FC|"]].describe().round(3).to_string())
# figure
def fig(mode):
    P = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12})
    f, ax = plt.subplots(1, 3, figsize=(17, 5.6) if sl else (7.2, 2.6)); f.subplots_adjust(left=0.06, right=0.99, bottom=0.15, top=0.88, wspace=0.3)
    a = ax[0]; a.hist(np.clip(l2, -2, 2), bins=np.linspace(-2, 2, 161), color=P.neutral.mid, log=True)
    for c, col in ((1.1, "#9A9A9A"), (1.2, "#6B8F71"), (1.5, "#C8553D"), (2.0, "#3B3B3B")):
        for v in (np.log2(c), -np.log2(c)): a.axvline(v, color=col, lw=1.2 if sl else 0.6, ls="--")
    a.axvline(-1, color="#3B6FB6", lw=1.2 if sl else 0.6, ls=":")
    a.set_xlabel("log2 fold change (knockdown / control)"); a.set_ylabel("TF x gene pairs"); a.set_title("all pairs (clipped at ±2)")
    from matplotlib.lines import Line2D
    a.legend([Line2D([], [], color=c, ls="--") for c in ("#9A9A9A", "#6B8F71", "#C8553D", "#3B3B3B")] + [Line2D([], [], color="#3B6FB6", ls=":")], ["±1.1x", "±1.2x", "±1.5x", "±2x", "0.5x"], frameon=False, loc="upper right")
    a = ax[1]; cs = np.array(CUTS); n = np.array([(OK & (np.abs(LFC) >= np.log2(c))).sum(1) for c in cs])
    a.fill_between(cs, np.percentile(n, 25, 1), np.percentile(n, 75, 1), color=P.neutral.light if hasattr(P.neutral, "light") else "#DDDDDD", label="25-75 % of TFs")
    a.plot(cs, np.median(n, 1), "o-", color="#C8553D", label="median TF"); a.set_yscale("log"); a.set_xlabel("symmetric cutoff (fold)"); a.set_ylabel("targets per TF"); a.set_title(f"targets per TF ({len(TFS)} TFs)")
    for c, v in zip(cs, np.median(n, 1)): a.annotate(f"{int(v)}", (c, v), textcoords="offset points", xytext=(4, 5), fontsize=11 if sl else 5)
    a.legend(frameon=False)
    a = ax[2]; x = E["control-expression decile"]
    for col, nm, c in (("median |log2FC|", "median", "#9A9A9A"), ("90 %", "90th percentile", "#6B8F71"), ("99 %", "99th percentile", "#C8553D")): a.plot(x, 2 ** E[col], "o-", color=c, label=nm)
    a.axhline(1.5, color="#3B3B3B", ls="--", lw=0.8); a.set_xlabel("control expression decile (1 = lowest)"); a.set_ylabel("fold change (either direction)"); a.set_title("size of change by expression"); a.legend(frameon=False); a.set_xticks(range(1, 11))
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/fold_change_distribution_{mode}.{e}", dpi=300 if e == "png" else None)
    plt.close(f)
fig("slide"); fig("paper"); print("done", flush=True)
