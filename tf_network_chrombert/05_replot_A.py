"""Redraw Analysis A heatmaps from the saved TSV matrices."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfnet_common import *  # noqa
cells = tf_cells()
for d in ("A_encoding", "A_encoding_ds1000"):
    for v in ("A1_cobound", "A2_cobound_open"):
        nb = pd.read_csv(f"{OUT}/{d}/{v}_hub_bias.tsv", sep="\t").shape[0]
        for kind in ("spearman", "jaccard"):
            M = pd.read_csv(f"{OUT}/{d}/{v}_{kind}.tsv", sep="\t", index_col=0)
            tfs = list(M.index); M = M.to_numpy()
            if kind == "spearman":
                clustered_heatmap(M, tfs, f"{OUT}/{d}/{v}_{kind}.png", f"{d}/{v}: Spearman of 5-level status",
                                  vmin=None, cells=cells)
            else:
                clustered_heatmap(M, tfs, f"{OUT}/{d}/{v}_{kind}.png", f"{d}/{v}: Jaccard (positive)", vmin=0,
                                  vmax=float(np.nanpercentile(upper(M), 99)), cmap="Reds", cells=cells)
print("done")
