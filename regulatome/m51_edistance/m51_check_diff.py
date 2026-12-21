# m51 check: why the KD - NTC log1p difference (m51 Part C) differs from m49 in a few genes; is the paper score affected.
import numpy as np, pandas as pd, scipy.sparse as sp
R = "/work/users/d/y/dyy12/XuLab/regulatome"
s = open(f"{R}/m48_stage1_top10k/m48_tables.py").read(); exec(s[:s.index("VERS = {")])
O = f"{R}/m51_edistance/out"  # after the exec
GS = np.load(f"{O}/ntc_gem_stats.npz", allow_pickle=True); sym = GS["genes"].astype(str)
F49 = np.load(f"{R}/m49_z_fold_change/out/unit_fold_change.npz", allow_pickle=True); g49 = F49["genes"].astype(str)
dup_all = pd.Series(sym[sym != "."]).value_counts(); dup_all = set(dup_all[dup_all > 1].index); dup49 = pd.Series(g49).value_counts(); dup49 = set(dup49[dup49 > 1].index)
print("symbols duplicated in the full gene table:", len(dup_all), "| in the m49/m23 gene list (NTC detection >= 1%):", len(dup49), "| of these in the 11,228 universe:", len(set(UG) & dup_all), sorted(set(UG) & dup_all)[:30])
gp = pd.Series(np.arange(len(sym)), index=sym); gp_last = gp[~gp.index.duplicated(keep="last")]
# which full-table column m49 used for each universe gene: m49 genes = sym[cg]; last duplicate within cg
gm = pd.read_parquet("/work/users/d/y/dyy12/XuLab/data/x_atlas_orion/hf_sample/gene_metadata.parquet")
det = GS["detected"].sum(0) / GS["n"].sum(); cg = np.flatnonzero((det >= .01) & (sym != ".")); assert (sym[cg] == g49).all()
c49 = pd.Series(cg, index=g49); c49 = c49[~c49.index.duplicated(keep="last")]
diffcol = [g for g in UG if gp_last[g] != c49[g]]
print("universe genes where the m51 column (last duplicate in the full table) differs from the m49 column (last duplicate among genes with NTC detection >= 1%):", len(diffcol), diffcol)
# recompute m51 Part C difference for one unit and compare per gene
KD = sp.load_npz(f"{O}/kd_cells.npz").tocsc(); KO = pd.read_csv(f"{O}/kd_cells.tsv.gz", sep="\t"); u = "ADNP|all"; ix = np.flatnonzero(KO.gene_target.values == "ADNP")
ng = np.bincount(KO.gem.values[ix], minlength=len(GS["n"])).astype(float); w = ng / ng.sum()
def dcol(c): return float(np.asarray(KD[ix][:, c].mean()).ravel()[0] - (w * GS["mean"][:, c]).sum())
k = list(F49["units"].astype(str)).index(u); g49i = {g: i for i, g in enumerate(g49)}
rows = []
for g in UG:
    a = dcol(gp_last[g]); b = float(F49["logdiff"][k][list(g49).index(g) if g not in dup49 else len(g49) - 1 - list(g49[::-1]).index(g)])
    if abs(a - b) > 1e-4: rows.append((g, a, b, g in dup_all))
print("ADNP genes with |m51 - m49| > 1e-4:", len(rows)); print(pd.DataFrame(rows, columns=["gene", "m51", "m49", "duplicated symbol"]).head(20).to_string(index=False))
print("the paper score uses the same column mapping as m51 Part C (gp last duplicate in the full table), and the Stage 1 z / OK mask come from m23 (m49 mapping)")
