# m67 Amendment 1 B: per-cell total UMI and genes detected for each knockdown unit's top-25 % cells and the lane-matched control cells.
import glob, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
R = "/work/users/d/y/dyy12/XuLab/regulatome"; A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = f"{R}/m23_sgrna_top25/out/matrices"; O = f"{R}/m67_fc_cutoff_distribution/out"
gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own]; sel = {(int(g), b): (t, gt) for g, b, t, gt in zip(CS.gem, CS.cell_barcode, CS.gene_target, CS.guide_target)}
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
NU, NGD, KD = [], [], {}
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
    ngd = np.diff(t["gene_token_id"].combine_chunks().offsets.to_numpy()); umi = o.total_counts.values.astype(float)
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
    NU.append(umi[ntc]); NGD.append(ngd[ntc])
    for r in np.flatnonzero(ok & ~ntc):
        k = sel.get((gi, o.cell_barcode.iat[r]))
        if k is None: continue
        u = (k[0], k[1] if k[0] in dual else "."); KD.setdefault(u, []).append((gi, umi[r], ngd[r]))
    print(os.path.basename(f), int(ntc.sum()), flush=True); del t, o
def wmed(v, w):
    o = np.argsort(v); c = np.cumsum(w[o]); return float(v[o][np.searchsorted(c, c[-1] / 2)])
rows = []
for g in sorted({k[0] for k in KD}):
    ks = sorted(k for k in KD if k[0] == g)
    for c, k in enumerate(ks):
        a = np.array(KD[k]); gi = a[:, 0].astype(int); ng = np.bincount(gi, minlength=len(fs)); n = ng.sum()
        ref_umi = sum(ng[j] * NU[j].mean() for j in np.flatnonzero(ng)) / n
        vv = np.concatenate([NGD[j] for j in np.flatnonzero(ng)]); ww = np.concatenate([np.full(len(NGD[j]), ng[j] / len(NGD[j])) for j in np.flatnonzero(ng)])
        vu = np.concatenate([NU[j] for j in np.flatnonzero(ng)])
        rows.append({"unit": f"{g}|construct{c + 1}" if g in dual else f"{g}|all", "cells": int(n), "knockdown mean UMI": a[:, 1].mean(), "control mean UMI (lane-matched)": ref_umi,
                     "knockdown median UMI": float(np.median(a[:, 1])), "control median UMI (lane-matched)": wmed(vu, ww),
                     "knockdown median genes": float(np.median(a[:, 2])), "control median genes (lane-matched)": wmed(vv, ww)})
pd.DataFrame(rows).to_csv(f"{O}/shift_cell_stats_units.tsv", sep="\t", index=False); print("done", len(rows), flush=True)
