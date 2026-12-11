# m70 (SPEC.md): before / after knockdown plot at |z| >= 2, linked vs expression-matched random genes.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; TFS = list(TFS); NT = len(TFS)
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m70_before_after_z2"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
UPC, DNC, GRY, INK = "#C8553D", "#3B6FB6", "#9A9A9A", "#1A1A1A"
KD_, NC_ = {}, {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); b = np.full(NGn, np.nan); a[mc] = FU["kd_cp10k"][k][ci]; b[mc] = FU["ntc_cp10k"][k][ci]; KD_.setdefault(t, []).append(a); NC_.setdefault(t, []).append(b)
KD = np.vstack([np.mean(KD_[t], 0) for t in TFS]); NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); assert np.isfinite(KD[OK]).all() and np.isfinite(NC[OK]).all()
Zr = np.nan_to_num(Z); Zr[~OK] = 0; UP = OK & (Zr >= 2); DN = OK & (Zr <= -2); assert int((UP | DN).sum()) == 63954
L = CUR & OK; WL = np.flatnonzero(L.sum(1) > 0); assert len(WL) == 56
prec = (L & (UP | DN)).sum(1) / np.maximum(L.sum(1), 1) * 100; med = np.median(prec[WL]); MEDTF = TFS[sorted(WL, key=lambda i: (abs(prec[i] - med), TFS[i]))[0]]
EX = ["NRF1", "E4F1", "DNMT1", "CTCF", "HOXB8", MEDTF]; print("median-precision TF", MEDTF, round(med, 3), flush=True)
ND = 1000
def draw(rng, need, pools_by_dec):
    used = set(); out = []
    avail = {d: list(rng.permutation(p)) for d, p in pools_by_dec.items()}
    for d, c in need.items():
        got = 0; k = 0
        while got < c:
            for dd in ([d] if k == 0 else [d - k, d + k]):
                while got < c and avail.get(dd):
                    out.append(avail[dd].pop()); got += 1
            k += 1
            if k > 10: break
    return np.array(out, int)
RES, SETS = [], {}
for i in WL:
    rng = np.random.default_rng(20261211 + int(i)); ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(L[i]); nl = np.setdiff1d(ok, lk)
    dec = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values; dg = np.full(NGn, -1); dg[ok] = dec
    sub = len(lk) > len(nl); lks = np.sort(rng.choice(lk, len(nl), replace=False)) if sub else lk
    need = pd.Series(dg[lks]).value_counts().sort_index(); pools = {d: nl[dg[nl] == d] for d in range(10)}
    sh = []; d0 = None
    for k in range(ND):
        g = draw(rng, need.to_dict(), pools); assert len(g) == len(lks) and len(np.unique(g)) == len(g)
        if k == 0: d0 = g
        sh.append(100 * (UP[i, g] | DN[i, g]).mean())
    sh = np.array(sh); sl = 100 * (UP[i, lks] | DN[i, lks]).mean(); SETS[TFS[i]] = (lks, d0, sh, sub, len(lk))
    RES.append({"TF": TFS[i], "Stage 1 linked genes": len(lk), "non-linked testable genes": len(nl), "linked list subsampled": sub, "n per panel": len(lks),
                "linked up (z >= 2)": int(UP[i, lks].sum()), "linked down (z <= -2)": int(DN[i, lks].sum()), "linked share |z| >= 2 %": sl,
                "random draw 0 up": int(UP[i, d0].sum()), "random draw 0 down": int(DN[i, d0].sum()), "random draw 0 share %": 100 * (UP[i, d0] | DN[i, d0]).mean(),
                "random share median %": np.median(sh), "random 2.5 %": np.percentile(sh, 2.5), "random 97.5 %": np.percentile(sh, 97.5), "random min %": sh.min(), "random max %": sh.max(),
                "linked / random median": sl / np.median(sh) if np.median(sh) else np.nan, "empirical p (random >= linked)": np.nan if sub else (1 + (sh >= sl).sum()) / (1 + ND), "Stage 1 precision at |z| >= 2 % (all links)": prec[i]})
RES = pd.DataFrame(RES)
def style(mode):
    rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 4, "ytick.major.size": 4, "legend.fontsize": 12})
    return sl
def lines(ax, i, g, sl):
    a = np.log2(NC[i, g] + 1); b = np.log2(KD[i, g] + 1); u = UP[i, g]; d = DN[i, g]; gr = ~(u | d)
    for m, c, al, lw, z in ((gr, GRY, 0.18, 0.5 if sl else 0.25, 1), (d, DNC, 0.9, 1.3 if sl else 0.6, 3), (u, UPC, 0.9, 1.3 if sl else 0.6, 3)):
        if m.sum(): ax.plot(np.vstack([np.zeros(m.sum()), np.ones(m.sum())]), np.vstack([a[m], b[m]]), color=c, alpha=al, lw=lw, zorder=z, solid_capstyle="round")
    bp = ax.boxplot([a, b], positions=[-0.14, 1.14], widths=0.12, showfliers=False, patch_artist=True, zorder=4)
    for p in bp["boxes"]: p.set(facecolor="white", edgecolor=INK, lw=0.9 if sl else 0.5)
    for k in ("whiskers", "caps", "medians"):
        for p in bp[k]: p.set(color=INK, lw=0.9 if sl else 0.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "Knockdown"]); ax.set_xlim(-0.3, 1.3)
    return int(u.sum()), int(d.sum())
def fig_tf(t, mode):
    sl = style(mode); i = TFS.index(t); lks, d0, sh, sub, nlk = SETS[t]
    fig = plt.figure(figsize=(13.33, 6.2) if sl else (7.1, 3.2)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.28, left=0.07, right=0.985, bottom=0.2 if sl else 0.19, top=0.84)
    a0 = fig.add_subplot(gs[0]); a1 = fig.add_subplot(gs[1], sharey=a0); a2 = fig.add_subplot(gs[2])
    for ax, g, ttl in ((a0, lks, f"ABC-linked genes (n = {len(lks):,})"), (a1, d0, f"Random genes, same expression (n = {len(d0):,})")):
        u, d = lines(ax, i, g, sl); ax.set_title(f"{ttl}\nup {u:,}, down {d:,}", pad=6)
    a0.set_ylabel("Expression, log2(CP10k + 1)"); plt.setp(a1.get_yticklabels(), visible=False)
    vals = [(100 * UP[i, lks].mean(), 100 * DN[i, lks].mean()), (100 * UP[i, d0].mean(), 100 * DN[i, d0].mean())]
    for x, (u, d) in enumerate(vals):
        a2.bar(x, d, 0.6, color=DNC, zorder=2); a2.bar(x, u, 0.6, bottom=d, color=UPC, zorder=2)
    if not sub: a2.errorbar(1, sum(vals[1]), yerr=[[max(0, sum(vals[1]) - sh.min())], [max(0, sh.max() - sum(vals[1]))]], color=INK, lw=0.9 if sl else 0.5, capsize=5 if sl else 2.5, zorder=3)
    top = max(sum(vals[0]), sh.max()) * 1.22 + 0.5
    for x, v in enumerate(vals): a2.text(x, (sh.max() if x == 1 else sum(v)) + top * 0.03, f"{sum(v):.1f}%", ha="center", va="bottom", fontsize=12 if sl else 6)
    a2.set_xticks([0, 1]); a2.set_xticklabels(["Linked", "Random"]); a2.set_xlim(-0.6, 1.6); a2.set_ylim(0, top); a2.set_ylabel("Genes with |z| ≥ 2 (%)")
    a2.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=UPC), plt.Rectangle((0, 0), 1, 1, color=DNC)], labels=["up", "down"], loc="upper right", bbox_to_anchor=(1.05, 1.02), handlelength=0.9, borderaxespad=0)
    note = f"{t} knockdown. Red: z ≥ 2; blue: z ≤ −2; grey: |z| < 2. Random genes matched by control-expression decile (draw 0 of 1,000); error bar: range of the 1,000 draws."
    if sub: note += f" {t} has {nlk:,} linked genes, more than its {len(lks):,} unlinked genes; the linked list was subsampled to {len(lks):,} and the random set is every unlinked gene (no error bar)."
    fig.text(0.07, 0.025, note, fontsize=11 if sl else 5.5, color="#4D4D4D", wrap=True, va="bottom")
    return fig
for t in EX:
    for mode in ("slide", "paper"):
        f = fig_tf(t, mode)
        for ext in ("png", "pdf", "svg"): f.savefig(f"{PL}/before_after_z2_{t}_{mode}.{ext}", dpi=200 if mode == "slide" else 600)
        plt.close(f)
with PdfPages(f"{PL}/before_after_z2_all_TFs.pdf") as pp:
    for t in sorted(SETS): f = fig_tf(t, "slide"); pp.savefig(f); plt.close(f)
# pooled paired dot plot
nab = int((RES["linked share |z| >= 2 %"] > RES["random share median %"]).sum()); nbe = int((RES["linked share |z| >= 2 %"] < RES["random share median %"]).sum()); mdd = float(np.median(RES["linked share |z| >= 2 %"] - RES["random share median %"]))
nsig = int((RES["empirical p (random >= linked)"] < 0.05).sum()); nsub = int(RES["linked list subsampled"].sum())
for mode in ("slide", "paper"):
    sl = style(mode); fig, ax = plt.subplots(figsize=(7.5, 6.6) if sl else (3.0, 3.2)); fig.subplots_adjust(left=0.16, right=0.96, top=0.95, bottom=0.2 if sl else 0.22)
    for _, r in RES.iterrows():
        a, b = r["linked share |z| >= 2 %"], r["random share median %"]; c = UPC if a > b else (DNC if a < b else GRY)
        ax.plot([0, 1], [a, b], color=c, lw=1.0 if sl else 0.5, alpha=0.75, zorder=2); ax.scatter([0, 1], [a, b], s=22 if sl else 5, color=c, zorder=3, lw=0)
    ax.plot([0, 1], [RES["linked share |z| >= 2 %"].median(), RES["random share median %"].median()], color=INK, lw=2.4 if sl else 1.2, zorder=4)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["ABC-linked", "Random,\nsame expression"]); ax.set_xlim(-0.35, 1.35); ax.set_ylabel("Genes with |z| ≥ 2 (%)"); ax.set_ylim(0, None)
    fig.text(0.06, 0.02, textwrap.fill(f"56 TFs with links; one line per TF (random = median of 1,000 matched draws). Linked higher: {nab} TFs (red), lower: {nbe} (blue); median difference {mdd:+.2f} points; black: medians.", 80 if sl else 70),
             fontsize=11 if sl else 5.5, color="#4D4D4D", va="bottom")
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/linked_vs_random_share_z2_{mode}.{ext}", dpi=200 if sl else 600)
    plt.close(fig)
NOTES = ["Benchmark |z| >= 2 (m23 z, top-25 % cells). Up: z >= 2; down: z <= -2. Expression: m50 unit means, log2(CP10k + 1); knockdown = TF's top-25 % sgRNA cells, control = lane-matched non-targeting cells.",
         "Random: genes not linked to the TF, matched per control-expression decile, without replacement, borrowing from the nearest deciles when one runs short; 1,000 draws, numpy default_rng(20261211 + TF index); draw 0 plotted.",
         "Linked list subsampled to the number of unlinked genes when the TF has more links than unlinked genes (column 'linked list subsampled').",
         f"Empirical p = (1 + draws with share >= linked) / 1,001. Pooled: linked higher {nab}, lower {nbe}, median difference {mdd:+.3f} points; TFs with p < 0.05: {nsig} of {56 - nsub} testable ({nsub} subsampled TFs use every unlinked gene as the random set, so draws do not vary and p is not given). Median-precision TF: {MEDTF}."]
with pd.ExcelWriter(f"{O}/before_after_z2_counts.xlsx") as w:
    RES.to_excel(w, sheet_name="per_TF", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30); print(RES.round(3).to_string(index=False)); print("\n".join(NOTES)); print("done", flush=True)
