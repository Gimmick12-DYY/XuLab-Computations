# m67 (SPEC.md parts 1-3): distribution of knockdown fold change, targets per TF by cutoff.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
UP, DN, LK, GR = "#C8553D", "#3B6FB6", "#D98C1F", "#8C8C8C"
L = CUR & OK; NL = int(L.sum()); NP = int(OK.sum()); la, ll = LFC[OK], LFC[L]
assert int((OK & ((LFC >= np.log2(1.5)) | (LFC <= -1))).sum()) == 1859
CUTS = [1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0]
def row(cut, d, T):
    n_ = T.sum(1); ib = int((L & T).sum())
    return {"cutoff": cut, "direction": d, "targets (total)": int(T.sum()), "per TF median": float(np.median(n_)), "per TF mean": float(n_.mean()), "per TF min-max": f"{int(n_.min())}-{int(n_.max())}",
            "TFs >= 10": int((n_ >= 10).sum()), "TFs >= 50": int((n_ >= 50).sum()), "share of all pairs %": 100 * T.sum() / NP, "in both (Stage 1)": ib, "precision %": 100 * ib / NL, "recall %": 100 * ib / max(T.sum(), 1)}
rows, PT = [], {"TF": TFS, "genes tested": OK.sum(1), "linked genes": L.sum(1)}
for c in CUTS:
    U = OK & (LFC >= np.log2(c)); D = OK & (LFC <= -np.log2(c))
    rows += [row(f"{c}x", f"up >= {c}x", U), row(f"{c}x", f"down <= 1/{c}x ({1/c:.3f})", D), row(f"{c}x", "either", U | D)]
    PT[f"up >= {c}x"] = U.sum(1); PT[f"down <= 1/{c}x"] = D.sum(1); PT[f"either {c}x"] = (U | D).sum(1)
U = OK & (LFC >= np.log2(1.5)); D = OK & (LFC <= -1)
rows += [row("literal 50 %", "up >= 1.5x", U), row("literal 50 %", "down <= 0.5x", D), row("literal 50 %", "up >= 1.5x or down <= 0.5x", U | D)]
PT["literal down <= 0.5x"] = D.sum(1); PT["literal either"] = (U | D).sum(1)
S = pd.DataFrame(rows); PT = pd.DataFrame(PT)
q = [1, 5, 25, 50, 75, 95, 99]
PC = pd.DataFrame({"percentile": q, "all pairs log2FC": np.percentile(la, q), "all pairs fold": 2 ** np.percentile(la, q), "linked pairs log2FC": np.percentile(ll, q), "linked pairs fold": 2 ** np.percentile(ll, q)})
bins = np.log2([0.25, 0.5, 1/1.75, 1/1.5, 1/1.3, 1/1.2, 1/1.1, 1.1, 1.2, 1.3, 1.5, 1.75, 2, 4]); bins = np.concatenate([[-np.inf], bins, [np.inf]])
lab = ["< 0.25x", "0.25-0.5x", "0.5-0.57x", "0.57-0.67x", "0.67-0.77x", "0.77-0.83x", "0.83-0.91x", "0.91-1.1x", "1.1-1.2x", "1.2-1.3x", "1.3-1.5x", "1.5-1.75x", "1.75-2x", "2-4x", ">= 4x"]
HB = pd.DataFrame({"fold bin": lab, "all pairs": np.histogram(la, bins)[0], "linked pairs": np.histogram(ll, bins)[0]})
HB["all pairs %"] = 100 * HB["all pairs"] / NP; HB["linked pairs %"] = 100 * HB["linked pairs"] / NL
HO = "hist" in sys.argv
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx" if not HO else f"{O}/_scratch.xlsx") as w:
    pd.DataFrame({"README": [f"{len(TFS)} TFs x 11,228 genes; {NP:,} TF x gene pairs tested (Stage 1 OK mask, own gene removed); {NL:,} Stage 1 links (q <= 0.05, promoter + ABC + 10 kb).",
                  "log2FC = mean over knockdown units of log2((top-25% sgRNA cells mean CP10k + 0.1) / (GEM-weighted control mean CP10k + 0.1)).",
                  "Cutoff c: up = fold >= c; down = fold <= 1/c; literal 50 % rule: up >= 1.5x or down <= 0.5x.", "precision = in both / Stage 1 links; recall = in both / targets."]}).to_excel(w, "README", index=False)
    S.to_excel(w, "summary", index=False); PC.to_excel(w, "percentiles", index=False); HB.to_excel(w, "histogram_bins", index=False); PT.to_excel(w, "per_TF_counts", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S.round(3).to_string(index=False)); print(PC.round(4).to_string(index=False)); print(HB.round(3).to_string(index=False), flush=True)
TK = [0.5, 1/1.5, 1, 1.5, 2]; TL = ["0.5x", "0.67x", "1x", "1.5x", "2x"]
def setup(mode):
    P = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "axes.linewidth": 0.9})
    return P, sl
for mode in ("slide", "paper"):
    P, sl = setup(mode)
    f, a = plt.subplots(figsize=(12.9, 5.9) if sl else (4.8, 2.6)); f.subplots_adjust(left=0.09, right=0.99, bottom=0.14 if sl else 0.17, top=0.95)
    bb = np.linspace(-2, 2, 161)
    a.hist(np.clip(la, -2, 2), bins=bb, weights=np.full(len(la), 100 / len(la)), color=GR, alpha=0.55, label=f"all pairs\n{NP:,}")
    a.hist(np.clip(ll, -2, 2), bins=bb, weights=np.full(len(ll), 100 / len(ll)), histtype="step", color=LK, lw=1.8 if sl else 0.8, label=f"Stage 1 linked\n{NL:,}")
    a.set_yscale("log"); lw = 1.0 if sl else 0.5
    for c in (1.1, 1.2, 1.3, 1.5, 2.0):
        a.axvline(np.log2(c), color=UP, lw=lw, ls="--", alpha=0.8); a.axvline(-np.log2(c), color=DN, lw=lw, ls="--", alpha=0.8)
    yl = a.get_ylim()
    for c in (1.1, 1.2, 1.3, 1.5, 2.0):
        a.text(np.log2(c), yl[1], f"{c:g}x", color=UP, ha="center", va="bottom", fontsize=11 if sl else 5); a.text(-np.log2(c), yl[1], f"1/{c:g}", color=DN, ha="center", va="bottom", fontsize=11 if sl else 5)
    a.set_xticks(np.log2(TK)); a.set_xticklabels(TL); a.set_xlim(-1.6, 1.6)
    a.set_xlabel("fold change (knockdown / control)"); a.set_ylabel("% of pairs"); a.legend(frameon=False, loc="center left", bbox_to_anchor=(0, 0.6))
    f.subplots_adjust(top=0.9)
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/fc_distribution_{mode}.{e}", dpi=300 if sl else 600)
    plt.close(f)
np.save(f"{O}/median_up_down.npy", np.array([[np.median(PT[f"up >= {c}x"]), np.median(PT[f"down <= 1/{c}x"])] for c in CUTS]))
def bars(mode, noise=None):
    P, sl = setup(mode); m = np.load(f"{O}/median_up_down.npy")
    f, a = plt.subplots(figsize=(12.9, 5.9) if sl else (7.2, 2.6)); f.subplots_adjust(left=0.08, right=0.99, bottom=0.14 if sl else 0.18, top=0.93)
    x = np.arange(len(CUTS)); w = 0.38 if noise is None else 0.27; fs = 12 if sl else 5.5
    sets = [("up", m[:, 0], UP, -w / 2 if noise is None else -w), ("down", m[:, 1], DN, w / 2 if noise is None else 0)]
    if noise is not None: sets.append(("control cells, same size (median of 10 draws)", noise, "#BDBDBD", w))
    top = max(np.max(v) for _, v, _, _ in sets)
    for nm, v, col, off in sets:
        a.bar(x + off, v, width=w, color=col, label=nm)
        for xi, vi in zip(x + off, v): a.text(xi, vi + top * 0.012, f"{int(round(vi)):,}", ha="center", va="bottom", fontsize=fs, color=P.neutral.ink)
    a.set_xticks(x); a.set_xticklabels([f"{c:g}x" for c in CUTS]); a.set_xlim(-0.6, len(CUTS) - 0.4); a.set_ylim(0, top * 1.1)
    a.set_xlabel("fold-change cutoff (up ≥ cutoff, down ≤ 1/cutoff)"); a.set_ylabel("median number of target genes per TF"); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}")); a.legend(frameon=False)
    tag = "" if noise is None else "_with_noise"
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/median_targets_per_TF_by_fc_cutoff{tag}_{mode}.{e}", dpi=300 if sl else 600)
    plt.close(f)
if not HO:
    for mode in ("slide", "paper"): bars(mode)
print("done", flush=True)
