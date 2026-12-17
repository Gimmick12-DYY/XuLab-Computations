# m84 (SPEC.md, "Six repressor TFs, one panel each"): Perturb-seq fold change of all tested genes and of the ChIP-seq, raw and imputed linked genes for six TFs, boxes as Excel draws them.
import sys; sys.argv = ["x", "top2000"]; s7_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_boxes.py").read(); exec(s7_[:s7_.index("\nOUT, BX = [], {}\n")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SIX = ["EZH2", "MTF2", "HP1", "SETDB1", "ZNF282", "ZNF777"]; ARM = [(None, "All tested\ngenes", "#9A9A9A"), ("ChIP-seq", "ChIP-seq", "#2E7D5B"), ("Raw Binding-BC", "Raw", "#D98C1F"), ("Imputed, unmasked", "Imputed", "#7B5EA7")]; OD = f"{R}/m84_redo/out/six_tfs"; os.makedirs(OD, exist_ok=True); Z = M8["Z"].astype(float); assert Z.shape == F.shape and len(GEN) == F.shape[1]
O, L, SH = [], [], {}; fg, ax = plt.subplots(2, 3, figsize=(15, 10.5)); fg.subplots_adjust(left=.06, right=.99, top=.93, bottom=.07, hspace=.42, wspace=.2)
for k, t in enumerate(SIX):
    a = ax.flat[k]; i = list(TF).index(t); tr = a.get_xaxis_transform(); a.set_title(t, fontsize=17, fontweight="bold", pad=30); a.axhline(1, color="#777777", lw=.8, ls=(0, (4, 3)), zorder=0); al = np.flatnonzero(OK[i]); assert np.isfinite(F[i, al]).all()
    for j, (n, lab, c) in enumerate(ARM):
        g = al if n is None else np.flatnonzero(LV[n][i]); assert OK[i, g].all(); y = F[i, g]; nm = lab.replace("\n", " ") if n is None else n.replace(",", ""); a.text(j, 1.03, f"{len(y):,}" if len(y) else "", transform=tr, ha="center", fontsize=12)
        if not len(y): a.text(j, .5, "no ChIP-seq", transform=tr, ha="center", va="center", fontsize=12, color="#777777"); L.append(f"{t}|{nm}|0|no list||"); continue
        if len(y) < 5: a.plot([j] * len(y), y, "o", ms=5, mfc=c, mec="black", mew=.5); L.append(f"{t}|{nm}|{len(y)}|no box, fold changes " + " ".join(f"{v:.2f}" for v in y) + "||"); O.append(dict(TF=t, box=nm, genes=len(y), mean=y.mean())); continue
        q1, m, q3 = np.percentile(y, (25, 50, 75)); lo, hi = y[y >= q1 - 1.5 * (q3 - q1)].min(), y[y <= q3 + 1.5 * (q3 - q1)].max(); dl, dh = np.sort(y[y < lo]), np.sort(y[y > hi])
        a.boxplot([y], positions=[j], widths=.6, whis=1.5, patch_artist=True, manage_ticks=False, showmeans=True, boxprops=dict(facecolor=c, edgecolor="black", lw=.8), medianprops=dict(color="black", lw=1.4), whiskerprops=dict(lw=.9), capprops=dict(lw=.9), meanprops=dict(marker="x", ms=7, mec="black", mew=1.2), flierprops=dict(marker="o", ms=3.4, mfc=c, mec="black", mew=.25))
        O.append(dict(TF=t, box=nm, genes=len(y), mean=y.mean(), whisker_low=lo, Q1=q1, median=m, Q3=q3, whisker_high=hi, genes_below=len(dl), genes_above=len(dh), lowest=y.min(), highest=y.max())); f2 = lambda v: " ".join(f"{x:.2f}" for x in v); L.append(f"{t}|{nm}|{len(y)}|" + " ".join(f"{v:.3f}" for v in (y.mean(), lo, q1, m, q3, hi)) + f"|{f2(dl)}|{f2(dh)}")
    a.set_xticks(range(4), [r[1] for r in ARM], fontsize=13); a.set_xlim(-.55, 3.55); a.tick_params(axis="y", labelsize=12); a.set_ylim(0, None); [a.spines[z].set_visible(False) for z in ("top", "right")]
    if k % 3 == 0: a.set_ylabel("Fold change", fontsize=14)
    a.text(-.6, 1.03, "Genes", transform=tr, ha="right", fontsize=12); w3 = al[np.argsort(-F[i, al])[:3]]; print("TOP", t, [(GEN[h], round(float(F[i, h]), 2), [x[1] for x in ARM[1:] if LV[x[0]][i, h]]) for h in w3], "own gene tested:", t in GEN[al])
    SH[t] = pd.DataFrame({"gene": GEN[al], "fold change": F[i, al], "z": Z[i, al], **{f"in {x} top 2,000": np.where(LV[n][i, al], "yes", "no") if LV[n][i].any() else "no list" for n, x in (("ChIP-seq", "ChIP-seq"), ("Raw Binding-BC", "raw"), ("Imputed, unmasked", "imputed"))}}).sort_values("gene")
fg.savefig(f"{R}/m84_redo/plots/imputed_binding_input/six_tfs_fold_change_boxes_all_genes_chip_raw_imputed_top2000.png", dpi=300)
note = pd.DataFrame(dict(note=["Perturb-seq fold change after knockdown (all cells), one sheet per TF, one row per tested gene. Same values as the fold_change sheet of perturbseq_TF_by_gene_all_cells.xlsx.", "Lists: strength top 2,000 per TF, or all genes with any signal if there are fewer. Imputed = unmasked version.", "MTF2 has no ChIP-seq list. SETDB1 raw has 2 genes.", "boxes sheet: whiskers reach the last gene within 1.5 x the box height; genes_below and genes_above are the dots."]))
with pd.ExcelWriter(f"{OD}/six_tfs_fold_change_all_genes_chip_raw_imputed_top2000.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("boxes", pd.DataFrame(O)), *SH.items()):
        d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[y[0].column_letter], "width", 130 if n == "notes" else 22) for y in ws.iter_cols(max_row=1)]
        if n in SH: ws.auto_filter.ref = ws.dimensions
print("@@SIX"); print("\n".join(L)); print("done")
