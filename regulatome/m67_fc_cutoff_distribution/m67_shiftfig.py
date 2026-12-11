# m67 Amendment 6: raw vs centred cutoff counts with the overall per-TF shift, one figure.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.ticker import FuncFormatter
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"; PL = f"{B}/plots"; TFS = list(TFS); NT = len(TFS)
NZ = np.load(f"{O}/noise_draws.npz"); assert list(NZ["tfs"].astype(str)) == TFS; NOISE = NZ["noise_lfc"].astype(float); ND = NOISE.shape[0]
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C, med
LC, medR = centre(LFC); NCs = [centre(NOISE[r]) for r in range(ND)]; medN = np.array([m for _, m in NCs])  # ND x NT
CUTS = [1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0]
def cnt(M, c): return (OK & (M >= np.log2(c))).sum(1), (OK & (M <= -np.log2(c))).sum(1)
def table(real, noise):
    r = []
    for c in CUTS:
        u, d = cnt(real, c); ch = [cnt(n, c) for n in noise]
        r.append([np.median(u), np.median([np.median(a) for a, _ in ch]), np.median(d), np.median([np.median(b) for _, b in ch])])
    return np.array(r)
TR = table(LFC, list(NOISE)); TC = table(LC, [n for n, _ in NCs])
fr = 2 ** medR; fn = 2 ** np.median(medN, 0); fall = 2 ** medN.ravel()
o = np.argsort(fr); print("most shifted:", [(TFS[i], round(fr[i], 4)) for i in o[:5]]); print("least shifted:", [(TFS[i], round(fr[i], 4)) for i in o[-5:]])
print("knockdown median", round(np.median(fr), 4), "range", round(fr.min(), 4), round(fr.max(), 4), "; control draws median", round(np.median(fall), 4), "range", round(fall.min(), 4), round(fall.max(), 4), flush=True)
print(pd.DataFrame(np.hstack([TR, TC]), index=[f"{c}x" for c in CUTS], columns=["raw up", "raw up chance", "raw down", "raw down chance", "centred up", "centred up chance", "centred down", "centred down chance"]).to_string(), flush=True)
UPC, DNC, CHC, INK = "#C8553D", "#3B6FB6", "#BDBDBD", "#1A1A1A"
for mode in ("slide", "paper"):
    P = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9})
    f = plt.figure(figsize=(13.33, 7.5) if sl else (7.2, 4.2)); gs = f.add_gridspec(2, 2, width_ratios=[2.6, 1], hspace=0.42, wspace=0.22, left=0.075, right=0.985, top=0.93, bottom=0.1)
    top = max(TR.max(), TC.max()) * 1.2; fs = 11 if sl else 4.5; w = 0.2; x = np.arange(len(CUTS))
    for r, (T, ttl) in enumerate(((TR, "Fold change as measured"), (TC, "Each TF centred on its own median fold change"))):
        a = f.add_subplot(gs[r, 0])
        for k, (col, off, nm) in enumerate(((UPC, -1.5 * w, "up"), (CHC, -0.5 * w, "control cells (chance)"), (DNC, 0.5 * w, "down"), (CHC, 1.5 * w, None))):
            a.bar(x + off, T[:, k], width=w, color=col, label=nm)
            for xi, vi in zip(x + off, T[:, k]): a.text(xi, vi + top * 0.015, f"{int(round(vi)):,}", ha="center", va="bottom", rotation=90, fontsize=fs, color=INK)
        a.set_xticks(x); a.set_xticklabels([f"{c:g}x" for c in CUTS]); a.set_xlim(-0.6, len(CUTS) - 0.4); a.set_ylim(0, top); a.set_title(ttl, loc="left")
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v):,}")); a.set_ylabel("Median target genes per TF")
        if r == 0: a.legend(frameon=False, loc="upper right", ncol=3, handlelength=1.0, columnspacing=1.0)
        if r == 1: a.set_xlabel("Fold-change cutoff (up ≥ cutoff, down ≤ 1/cutoff)")
    a = f.add_subplot(gs[:, 1]); rng = np.random.default_rng(1)
    bp = a.boxplot([fr, fn], positions=[0, 1], widths=0.5, showfliers=False, patch_artist=True, zorder=1)
    for p in bp["boxes"]: p.set(facecolor="#F2F2F2", edgecolor="#8C8C8C", lw=0.8 if sl else 0.5)
    for k in ("whiskers", "caps", "medians"):
        for p in bp[k]: p.set(color="#8C8C8C", lw=0.8 if sl else 0.5)
    a.scatter(1 + rng.uniform(-0.18, 0.18, fall.size), fall, s=8 if sl else 1.5, color="#E3E3E3", lw=0, zorder=2)
    a.scatter(0 + rng.uniform(-0.15, 0.15, NT), fr, s=34 if sl else 6, color=DNC, lw=0, zorder=3, alpha=0.9)
    a.scatter(1 + rng.uniform(-0.15, 0.15, NT), fn, s=34 if sl else 6, color="#8C8C8C", lw=0, zorder=3, alpha=0.9)
    a.axhline(1, ls="--", color=INK, lw=0.9 if sl else 0.5, zorder=0)
    xs = 0 + rng.uniform(-0.15, 0.15, NT)  # unused jitter kept for seed stability
    for j, i in enumerate(o[:3]): a.annotate(TFS[i], (0, fr[i]), xytext=(-0.38, fr[i] + (j - 1) * 0.005), fontsize=11 if sl else 5, ha="right", va="center", arrowprops=dict(arrowstyle="-", lw=0.6 if sl else 0.3, color="#4D4D4D"))
    a.set_xticks([0, 1]); a.set_xticklabels(["Knockdown", "Control\ncells"]); a.set_xlim(-1.45, 1.5); a.set_ylabel("Median fold change of all genes, per TF"); a.set_title("Overall shift", loc="left")
    lo = min(fr.min(), fall.min()); a.set_ylim(lo - 0.01, max(1.01, fall.max() + 0.005))
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/fc_cutoff_raw_vs_centred_with_shift_{mode}.{e}", dpi=200 if sl else 600)
    plt.close(f)
print("done", flush=True)
