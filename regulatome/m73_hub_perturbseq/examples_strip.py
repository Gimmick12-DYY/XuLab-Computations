# m73 Addendum 3: per hub gene, log2 fold change under every knockdown (grey) with the gene's hub TFs highlighted.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/users/d/y/dyy12/XuLab/regulatome/m73_hub_perturbseq"; s = open(f"{B}/examples_fc.py").read(); exec(s[:s.index("out = []")])
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "svg.fonttype": "none", "pdf.fonttype": 42})
OBS, GRY, INK = "#C8553D", "#B5B5B5", "#1A1A1A"
G = {}
for hub, g, ts in rows:
    if g in gi: G.setdefault(hub, []).append((g, ts))
hubs = list(G); n = [len(G[h]) for h in hubs]
fig, axs = plt.subplots(len(hubs), 1, figsize=(7.2, 0.42 * sum(n) + 1.6), gridspec_kw={"height_ratios": n}, sharex=True)
rng = np.random.default_rng(1)
for ax, h in zip(axs, hubs):
    L = sorted(G[h], key=lambda x: -len(x[1]))
    for y, (g, ts) in enumerate(L):
        l = np.array([fc(t, g)[0] for t in TFS]); z = Z[:, gi[g]]; ok = np.isfinite(z) & np.isfinite(l); on = np.isin(TFS, list(ts)) & ok
        jy = rng.uniform(-.12, .12, len(TFS))
        ax.scatter(l[ok & ~on], y + jy[ok & ~on], s=9, color=GRY, lw=0, zorder=1)
        sig = np.abs(np.nan_to_num(z)) >= 2
        ax.scatter(l[ok & ~on & sig], y + jy[ok & ~on & sig], s=9, facecolor="none", edgecolor="#666666", lw=.6, zorder=1)
        ax.scatter(l[on], y + jy[on], s=26, color=OBS, edgecolor=INK, lw=np.where(sig[on], 1.2, 0.2), zorder=3)
        lab = np.flatnonzero(on & (sig | (np.abs(l) >= .3)))
        if on.sum() > 4 and (on & sig).sum() == on.sum(): lab = []; ax.annotate("all hub TFs *", (np.nanmax(l[on]), y), xytext=(6, 0), textcoords="offset points", fontsize=6.5, va="center")
        for i in lab: ax.annotate(TFS[i] + ("*" if sig[i] else ""), (l[i], y + jy[i]), xytext=(3, 3), textcoords="offset points", fontsize=6.5, color=INK)
        ax.text(1.005, y, f"{int((on & sig).sum())}/{int(on.sum())} hub TFs", transform=ax.get_yaxis_transform(), fontsize=6.5, va="center", color="#555555")
    ax.set_yticks(range(len(L))); ax.set_yticklabels([g for g, _ in L], fontsize=8); ax.set_ylim(len(L) - .5, -.5); ax.axvline(0, color=INK, lw=.5)
    ax.set_title(h, fontsize=9, loc="left"); ax.spines[["top", "right"]].set_visible(False)
axs[-1].set_xlabel("log2 fold change of the gene: log2[(knockdown CP10k + 0.1) / (control CP10k + 0.1)]", fontsize=8)
from matplotlib.lines import Line2D
axs[0].legend(handles=[Line2D([], [], marker="o", ls="", color=OBS, mec=INK, label="TF that binds this gene in the hub"), Line2D([], [], marker="o", ls="", color=GRY, label="other knockdowns"),
                       Line2D([], [], marker="o", ls="", mfc="none", mec="#666666", label="black ring / * = |z| >= 2")], fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3)
axs[0].set_xlim(-1.2, 1.2)
fig.text(.99, .995, "right: hub TFs whose knockdown changes the gene (|z| >= 2)", ha="right", va="top", fontsize=6.5, color="#555555")
fig.subplots_adjust(left=.12, right=.86, top=.92, bottom=.07, hspace=.25)
for ext in ("png", "pdf", "svg"): fig.savefig(f"{B}/plots/hub_genes_all_knockdowns.{ext}", dpi=250)
