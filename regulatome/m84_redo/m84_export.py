# m84 (SPEC.md, "Perturb-seq workbook"), step 2: one workbook with fold change, z, FDR and mean expression of every tested gene in every TF knockdown, corrected all-cell matrix.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter
R = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; O = f"{R}/out/perturbseq_export"; L_ = lambda p: np.load(f"{R}/out/{p}", allow_pickle=True)
M, P, Q, K, N = L_("guide_pooling/benchmark_all_cells_guides_pooled.npz"), L_("guide_pooling/pooled_fold_changes.npz"), L_("p_values/p_values.npz"), L_("fold_change_distribution/control_fold_changes.npz"), L_("fold_change_distribution/control_draws.npz")
TF = M["tfs"].astype(str); GN = M["genes"].astype(str); OK = M["OK"]; assert all((x["tfs"].astype(str) == TF).all() for x in (P, Q, K, N)) and (Q["genes"].astype(str) == GN).all() and (N["genes"].astype(str) == GN).all() and len(set(GN)) == len(GN)
b = lambda x: np.where(OK, x.astype(float), np.nan); lf, ct = b(P["lfc"]), b(P["control"]); kd = 2 ** lf * (ct + .1) - .1; assert np.nanmin(kd) > -1e-3; kd = np.maximum(kd, 0); fc = (kd + .1) / (ct + .1); Z, q = b(M["Z"]), b(Q["q_pooled"]); assert np.nanmax(np.abs(np.log2(fc) - lf)) < .02 and not np.isnan(Z[OK]).any()
X = pd.read_excel(f"{R}/out/gene_start/gene_start_vs_mane.xlsx", sheet_name=None); X = next(v for v in X.values() if {"name", "Ensembl_ID", "chr", "tss"} <= set(v.columns)).drop_duplicates("name").set_index("name").reindex(GN); print("genes without a position", int(X.chr.isna().sum()), "genes", len(GN))
GI = pd.DataFrame(dict(gene=GN, Ensembl_ID=X.Ensembl_ID.values, chromosome=X.chr.values, gene_start=X.tss.values, mean_control_CP10k=np.nanmean(ct, 0)))
I = pd.read_csv(f"{O}/per_tf_cells.tsv", sep="\t").set_index("TF").loc[TF].reset_index(); assert (I.cells.values == K["cells"]).all(); ok_, oc = N["own_kd"].astype(float), N["own_control"].astype(float); cv = lambda v: v.std(ddof=1) / v.mean()
I["own_gene_knockdown_pct"] = 100 * (1 - ok_ / np.where(oc > 0, oc, np.nan)); I["own_gene_knockdown_CP10k"], I["own_gene_control_CP10k"] = ok_, oc; I["tested_genes"] = OK.sum(1); I["genes_abs_z_2p5"] = (np.abs(np.nan_to_num(Z)) >= 2.5).sum(1); I["genes_FDR_10pct"] = (np.nan_to_num(q, nan=1) <= .1).sum(1)
I["CV_fold_change"] = [cv(fc[i, OK[i]]) for i in range(len(TF))]; I["CV_control_cells"] = [np.median([cv(2.0 ** K["lfc"][d, i, OK[i]].astype(float)) for d in range(20)]) for i in range(len(TF))]; assert I.genes_abs_z_2p5.sum() == 22304
NOTE = ["Data: X-Atlas/Orion Perturb-seq, HEK293T; 77 knocked-down TFs, %d genes; all sgRNA cells of a TF" % len(GN), "Version: corrected all-cell matrix of 2026-12-15 (cells of all guide pairs of a TF pooled); benchmark_all_cells_guides_pooled.npz, pooled_fold_changes.npz", "CP10k: counts per 10,000 counts of the cell, averaged over cells (not log)", "knockdown_CP10k: mean over the knockdown cells of the TF", "control_CP10k: mean over non-targeting control cells of the same lanes, weighted by the knockdown cells per lane", "fold_change: (knockdown CP10k + 0.1) / (control CP10k + 0.1); 1 = no change, below 1 = lower after the knockdown", "fold_change_TF_rows: the same numbers, one row per knocked-down TF, one column per gene", "log2_fold_change: log2 of fold_change", "z: difference of mean log1p(CP10k), knockdown minus control cells of the same lanes, divided by its standard error; Stage 1 target = |z| >= 2.5", "FDR: p value from 1,000 draws of control cells with the same cell number and lanes, pooled over genes of similar expression, Benjamini-Hochberg per TF", "Blank cell: the TF's own gene (or a gene not tested) in its own knockdown; the own gene is in per_TF_info", "gene_start: the start used for our ABC links (hg38); mean_control_CP10k: mean of control_CP10k over the 77 TFs", "CV_fold_change: SD / mean of the fold changes over the tested genes; CV_control_cells: the same for control cells posing as the knockdown, median of 20 draws", "HP1 = CBX1, CBX3 and CBX5 knockdown cells together"]
wb = Workbook(write_only=True); B = Font(bold=True); r4 = lambda v: None if v is None or (isinstance(v, float) and np.isnan(v)) else round(float(v), 4) if isinstance(v, (float, np.floating)) else v.item() if isinstance(v, np.generic) else v
def put(name, head, rows, freeze, w):
    ws = wb.create_sheet(name); ws.freeze_panes = freeze
    for k, x in enumerate(w): ws.column_dimensions[get_column_letter(k + 1)].width = x
    h = []
    for x in head: c = WriteOnlyCell(ws, value=x); c.font = B; h.append(c)
    ws.append(h)
    for r in rows: ws.append([r4(v) for v in r])
gi = GI.values.tolist(); S = lambda D: (gi[j] + D[:, j].tolist() for j in range(len(GN))); H = list(GI.columns) + list(TF); W = [14, 18, 12, 12, 20]
put("notes", ["notes"], [[n] for n in NOTE], "A2", [150]); put("per_TF_info", list(I.columns), I.values.tolist(), "B2", [12, 20] + [16] * 12); put("fold_change", H, S(fc), "F2", W); put("fold_change_TF_rows", ["knocked_down_TF"] + list(GN), ([t] + fc[i].tolist() for i, t in enumerate(TF)), "B2", [18])
for n, D in (("log2_fold_change", lf), ("z", Z), ("FDR", q), ("knockdown_CP10k", kd), ("control_CP10k", ct)): put(n, H, S(D), "F2", W)
f = f"{O}/perturbseq_TF_by_gene_all_cells.xlsx"; wb.save(f); pd.concat([GI, pd.DataFrame(fc.T, columns=TF)], axis=1).round(4).to_csv(f"{O}/perturbseq_fold_change_all_cells.tsv.gz", sep="\t", index=False)
d = pd.read_excel(f, sheet_name=["fold_change", "fold_change_TF_rows", "z", "knockdown_CP10k", "control_CP10k"]); a = d["fold_change"][list(TF)].values.T; assert np.nanmax(np.abs(a - fc)) < 1e-4 and (np.isnan(a) == ~OK).all() and np.nanmax(np.abs(d["fold_change_TF_rows"].iloc[:, 1:].values.astype(float) - fc)) < 1e-4
j = list(GN).index("MIDN"); i = list(TF).index("HOXC9"); print("check HOXC9-MIDN", fc[i, j], Z[i, j], kd[i, j], ct[i, j]); print("size MB", os.path.getsize(f) / 1e6, "blank", int((~OK).sum())); print(I.round(3).head(12).to_string()); print("done")
