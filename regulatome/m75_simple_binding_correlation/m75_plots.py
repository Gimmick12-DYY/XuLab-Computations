# m75 (SPEC.md) figures from out/simple_binding_correlation.xlsx
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/users/d/y/dyy12/XuLab/regulatome/m75_simple_binding_correlation"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True)
D = pd.read_excel(f"{B}/out/simple_binding_correlation.xlsx", sheet_name=["pooled", "per_TF", "binned"]); P, PO, BN = D["per_TF"], D["pooled"], D["binned"]
OURS, GREY = "#D98C1F", "#9A9A9A"; W = ["1 kb", "10 kb", "50 kb"]; YN = [("signed z", "Signed z"), ("|z|", "|z|")]
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False})
SIZES = {"slide": dict(fs=14, tk=12, w1=13.3, h1=7.2, w2=11.5, h2=4.8, w3=13.3, h3=6.8, ms=22, lw=1.6), "paper": dict(fs=7, tk=6, w1=7.2, h1=4.0, w2=6, h2=2.5, w3=7.2, h3=3.7, ms=5, lw=0.8)}
def clean(a, tk):
    for s in ("top", "right"): a.spines[s].set_visible(False)
    a.tick_params(labelsize=tk)
def save(fig, name):
    for e in ("png", "pdf", "svg"): fig.savefig(f"{PL}/{name}.{e}", dpi=300)
    plt.close(fig)
for mode, S in SIZES.items():
    fs, tk, lw = S["fs"], S["tk"], S["lw"]
    # (1) per-TF rho, rows = y, cols = window
    fig, ax = plt.subplots(2, 3, figsize=(S["w1"], S["h1"]), sharey="row"); fig.subplots_adjust(left=0.08, right=0.99, bottom=0.08, top=0.86, hspace=0.32, wspace=0.08)
    for r, (yn, yl) in enumerate(YN):
        for c, w in enumerate(W):
            a = ax[r, c]; d = P[(P.window == w) & (P.score == "reads") & (P.gene_set == "all genes") & (P.y == yn)].sort_values("rho").reset_index(drop=True); x = np.arange(len(d))
            a.fill_between(x, d.swap_lo, d.swap_hi, color=GREY, alpha=0.4, lw=0, step="mid", label="Swapped TF, 95% range"); a.scatter(x, d.ceiling, marker="_", s=S["ms"] * 1.6, color="k", lw=lw, label="Noise ceiling")
            a.vlines(x, d.boot_lo, d.boot_hi, color=OURS, lw=lw * 0.8, alpha=0.6); a.scatter(x, d.rho, s=S["ms"], color=OURS, zorder=3, lw=0, label="Own TF")
            a.axhline(0, color="k", lw=0.6); a.set_xticks([]); a.set_xlim(-1, len(d)); clean(a, tk)
            if r == 0: a.set_title(f"±{w}", fontsize=fs)
            if c == 0: a.set_ylabel(f"Spearman rho, {yl[0].lower() + yl[1:]}", fontsize=fs)
            if r == 1: a.set_xlabel("TFs, ordered by rho", fontsize=fs)
    h, l = ax[0, 0].get_legend_handles_labels(); o = [l.index(k) for k in ("Own TF", "Swapped TF, 95% range", "Noise ceiling")]; fig.legend([h[k] for k in o], [l[k] for k in o], loc="upper center", ncol=3, frameon=False, fontsize=tk)
    save(fig, f"rho_per_TF_{mode}")
    # (2) pooled medians, the 56 TFs of m74, all genes
    Q = PO[(PO.gene_set == "all genes") & (PO.group == "56 with links") & PO.score.isin(["ABC sum", "peak signal", "reads"])]; R = [("ABC sum", None, "ABC sum"), ("peak signal", None, "Peak signal")] + [("reads", w, f"Reads ±{w}") for w in W]
    fig, ax = plt.subplots(1, 2, figsize=(S["w2"], S["h2"]), sharey=True, sharex=True); fig.subplots_adjust(left=0.15, right=0.98, bottom=0.17, top=0.78, wspace=0.08)
    for c, (yn, yl) in enumerate(YN):
        a = ax[c]
        for j, (s, w, _) in enumerate(R):
            q = Q[(Q.score == s) & (Q.y == yn) & (Q.window.isna() if w is None else Q.window == w)]; assert len(q) == 1; q = q.iloc[0]
            a.barh(j, q.swap_median_hi - q.swap_median_lo, left=q.swap_median_lo, height=0.5, color=GREY, alpha=0.6, lw=0, label="Swapped TFs, 95% range" if j == 0 else None); a.scatter(q.median_rho, j, s=S["ms"] * 3, color=OURS, zorder=3, lw=0, label="Own TF, median" if j == 0 else None)
        a.axvline(0, color="k", lw=0.6); a.set_yticks(range(len(R))); a.set_yticklabels([k[2] for k in R]); clean(a, tk); a.set_title(yl, fontsize=fs); a.set_xlabel("Median Spearman rho", fontsize=fs)
    ax[0].invert_yaxis(); h, l = ax[0].get_legend_handles_labels(); o = [l.index(k) for k in ("Own TF, median", "Swapped TFs, 95% range")]; fig.legend([h[k] for k in o], [l[k] for k in o], loc="upper center", ncol=2, frameon=False, fontsize=tk)
    save(fig, f"pooled_medians_{mode}")
    # (3) binned means, +-10 kb
    T = list(BN.TF.unique()); fig, ax = plt.subplots(2, len(T), figsize=(S["w3"], S["h3"]), sharex=True, sharey="row"); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.1, top=0.86, hspace=0.14, wspace=0.1)
    for r, (yn, yl) in enumerate(YN):
        for c, t in enumerate(T):
            a = ax[r, c]; d = BN[(BN.TF == t) & (BN.y == yn)]
            a.plot(d.bin, d.other_TFs_mean, color=GREY, lw=lw * 1.5, marker="o", ms=S["ms"] ** 0.5 * 0.7, label="Other TFs, mean"); a.errorbar(d.bin, d.mean_y, yerr=[d.mean_y - d.lo, d.hi - d.mean_y], fmt="o", color=OURS, ms=S["ms"] ** 0.5, lw=lw * 0.8, label="Own TF")
            if r == 0: a.axhline(0, color="k", lw=0.6); a.set_title(t, fontsize=fs)
            a.set_xticks([1, 5, 10, 15, 20]); clean(a, tk)
            if c == 0: a.set_ylabel(f"Mean {yl[0].lower() + yl[1:]}", fontsize=fs)
            if r == 1: a.set_xlabel("Read-count bin", fontsize=fs)
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, frameon=False, fontsize=tk)
    save(fig, f"binned_means_{mode}")
print("plots done")
