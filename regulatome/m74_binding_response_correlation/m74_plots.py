# m74 (SPEC.md) figures from out/*.pkl
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, os
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/users/d/y/dyy12/XuLab/regulatome/m74_binding_response_correlation"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True)
P = pd.read_pickle(f"{O}/per_tf.pkl"); BN = pd.read_pickle(f"{O}/binned.pkl")
OURS, GREY, UP, DN = "#D98C1F", "#9A9A9A", "#C8553D", "#3B6FB6"
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42})
SIZES = {"slide": dict(fs=13, w1=13.3, h1=7.2, w2=11, h2=5.2, w3=7, h3=5.2, ms=40), "paper": dict(fs=7, w1=7.2, h1=4.2, w2=6, h2=2.9, w3=3.4, h3=2.6, ms=8)}
def clean(a):
    for s in ("top", "right"): a.spines[s].set_visible(False)
def save(fig, name):
    for e in ("png", "pdf", "svg"): fig.savefig(f"{PL}/{name}.{e}", dpi=300)
    plt.close(fig)
for mode, S in SIZES.items():
    fs = S["fs"]
    # (1) per-TF rho, ABC sum, rows = gene set, cols = y
    fig, ax = plt.subplots(2, 2, figsize=(S["w1"], S["h1"])); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.1, top=0.93, hspace=0.45, wspace=0.18)
    for r, gs in enumerate(["linked genes", "all genes"]):
        for c, yn in enumerate(["signed z", "|z|"]):
            a = ax[r, c]; d = P[(P.score == "1 ABC sum") & (P.gene_set == gs) & (P.y == yn)].dropna(subset=["rho"]).sort_values("rho").reset_index(drop=True); x = np.arange(len(d))
            a.fill_between(x, d.swap_lo, d.swap_hi, color=GREY, alpha=0.35, lw=0, step="mid"); a.plot(x, d.swap_mean, color=GREY, lw=1)
            a.vlines(x, d.boot_lo, d.boot_hi, color=OURS, lw=0.8, alpha=0.6); a.scatter(x, d.rho, s=S["ms"], color=OURS, zorder=3, lw=0)
            a.axhline(0, color="k", lw=0.6); a.set_xticks([]); a.set_xlim(-1, len(d)); clean(a)
            a.set_title(f"{'Signed z' if yn == 'signed z' else '|z|'}, {gs}", fontsize=fs, loc="left"); a.tick_params(labelsize=fs * 0.9)
            if c == 0: a.set_ylabel("Spearman rho", fontsize=fs)
            if r == 1: a.set_xlabel("TFs, ordered by rho", fontsize=fs)
    save(fig, f"rho_per_TF_{mode}")
    # (2) by class, signed z, linked genes
    CLS = [("4 ABC sum P", "Promoter"), ("4 ABC sum E", "Enhancer"), ("4 ABC sum R", "Repressive"), ("4 ABC sum O", "Other"), ("5 signed (P+E-R)", "P + E - R")]
    fig, ax = plt.subplots(1, 2, figsize=(S["w2"], S["h2"]), sharey=False); fig.subplots_adjust(left=0.08, right=0.99, bottom=0.14, top=0.9, wspace=0.22)
    for k, gs in enumerate(["linked genes", "all genes"]):
        a = ax[k]; NS_ = {}
        for j, (s, lab) in enumerate(CLS):
            d = P[(P.score == s) & (P.gene_set == gs) & (P.y == "signed z")].dropna(subset=["rho"])
            if not len(d): continue
            jit = np.random.default_rng(j).uniform(-0.18, 0.18, len(d)); a.scatter(j + jit, d.rho, s=S["ms"] * 0.7, color=OURS, alpha=0.75, lw=0)
            a.hlines(d.swap_mean.median(), j - 0.32, j + 0.32, color=GREY, lw=3); md = d.rho.median(); a.hlines(md, j - 0.32, j + 0.32, color="k", lw=2.2)
            NS_[j] = len(d)
        a.axhline(0, color="k", lw=0.6); a.set_xticks(range(len(CLS))); a.set_xticklabels([f"{l}\nn={NS_.get(j, 0)}" for j, (_, l) in enumerate(CLS)], fontsize=fs * 0.85); a.tick_params(axis="y", labelsize=fs * 0.9); clean(a)
        a.set_title(f"Signed z, {gs}", fontsize=fs, loc="left")
        if k == 0: a.set_ylabel("Spearman rho", fontsize=fs)
    save(fig, f"rho_by_class_{mode}")
    # (3) binned scatter
    fig, a = plt.subplots(figsize=(S["w3"], S["h3"])); fig.subplots_adjust(left=0.17, right=0.97, bottom=0.17, top=0.9)
    a.errorbar(BN.bin, BN.mean_y, yerr=[BN.mean_y - BN.lo, BN.hi - BN.mean_y], fmt="o", color=OURS, ms=S["ms"] ** 0.5, lw=1, capsize=0)
    a.axhline(0, color="k", lw=0.6); clean(a); a.tick_params(labelsize=fs * 0.9); a.set_xticks([1, 5, 10, 15, 20])
    a.set_xlabel(f"{BN.score.iloc[0][2:].capitalize()} bin (low to high)", fontsize=fs); a.set_ylabel(f"Mean {BN.y.iloc[0]}", fontsize=fs); a.set_title(f"{BN.TF.iloc[0]}, linked genes", fontsize=fs, loc="left")
    save(fig, f"binned_scatter_{mode}")
print("plots done")
