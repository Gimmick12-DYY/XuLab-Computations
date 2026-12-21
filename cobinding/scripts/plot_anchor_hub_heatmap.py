#!/usr/bin/env python3
"""fig3b: anchor hub cores in the cliques of >= --min-tfs TFs x TF (cliques of that TF that
include the core), rows labelled by nearest gene, with HEK293 cCRE class and loop-anchor flag."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

plt.rcParams.update({"font.size": 12, "svg.fonttype": "none"})
CC = {"promoter-like (H3K4me3)": "#D81B60", "enhancer-like (H3K27ac)": "#F2B705",
      "CTCF-only": "#0072B2", "none": "#DDDDDD"}

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--named", type=Path, required=True)
ap.add_argument("--anchor", type=Path, required=True)
ap.add_argument("--min-tfs", type=int, default=10)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
m = pd.read_csv(a.named, sep="\t")
an = pd.read_csv(a.anchor, sep="\t").set_index("core")
m = m[m.n_tfs >= a.min_tfs].reset_index(drop=True)
rec = []
for i, r in m.iterrows():
    for x in r.tfs.split(","):
        t, n = x[:-1].split("(")
        rec.append((i, t, int(n)))
M = pd.DataFrame(rec, columns=["i", "tf", "n"]).pivot(index="i", columns="tf", values="n").fillna(0)
M = M[M.astype(bool).sum().sort_values(ascending=False).index]
fig = plt.figure(figsize=(18, 0.2 * len(M) + 4))
ax = fig.add_axes([0.16, 0.1, 0.72, 0.82])
axc = fig.add_axes([0.885, 0.1, 0.015, 0.82])
axl = fig.add_axes([0.905, 0.1, 0.015, 0.82])
im = ax.imshow(np.log2(M.values + 1), aspect="auto", cmap="magma_r", interpolation="nearest")
ax.set_xticks(range(M.shape[1]), M.columns, rotation=90, fontsize=10)
ax.set_yticks(range(M.shape[0]), [f"{m.gene_symbol[i]}  {m.locus_raw[i]}  ({m.n_tfs[i]})" for i in M.index], fontsize=8)
cls = [an.loc[m.locus_raw[i], "ccre"] for i in M.index]
axc.imshow(np.array([[matplotlib.colors.to_rgb(CC[c])] for c in cls]), aspect="auto")
lp = [an.loc[m.locus_raw[i], "on_loop_anchor"] for i in M.index]
axl.imshow(np.array([[(0.0, 0.45, 0.7) if v == 1 else (0.93, 0.93, 0.93)] for v in lp]), aspect="auto")
for x, lab in ((axc, "cCRE"), (axl, "loop\nanchor")):
    x.set_xticks([]); x.set_yticks([]); x.set_title(lab, fontsize=10)
cax = fig.add_axes([0.35, 0.03, 0.3, 0.012])
fig.colorbar(im, cax=cax, orientation="horizontal").set_label("log2 (cliques of that TF that include the core + 1)")
fig.legend(handles=[Patch(color=v, label=k) for k, v in CC.items()] + [Patch(color=(0, 0.45, 0.7), label="on a Hi-C loop anchor (0.7)")],
           loc="lower right", frameon=False, fontsize=10, bbox_to_anchor=(0.99, 0.0))
fig.suptitle(f"Hub cores in the cliques of ≥{a.min_tfs} TFs (n = {len(M)}, ENCODE blacklist removed); rows: nearest gene, core, TF count",
             x=0.16, ha="left", fontsize=15, fontweight="bold")
fig.savefig(a.out.with_suffix(".png"), dpi=200, bbox_inches="tight", facecolor="white")
fig.savefig(a.out.with_suffix(".svg"), bbox_inches="tight", facecolor="white")
print("wrote", a.out.with_suffix(".png"), len(M))
