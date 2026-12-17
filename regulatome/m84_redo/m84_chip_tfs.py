# m84 (SPEC.md, "The same boxes for all 19 TFs with ChIP-seq"): Perturb-seq fold change of all tested genes and of the ChIP-seq, raw and imputed linked genes, strength top 2,000, one panel per TF.
import sys; sys.argv = ["x", "top2000"]; s7_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_boxes.py").read(); exec(s7_[:s7_.index("\nOUT, BX = [], {}\n")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
o19 = "EZH2 WIZ MLX ZNF644 MBD3 ZIC2 SETDB1 RELA HP1 CTCF ZNF143 ZNF282 PCGF6 RBPJ FOXK1 ZBTB7A MAZ ZNF768 ZNF777".split(); assert sorted(o19) == sorted(TF[i] for i in I19)
ARM = [(None, "All", "#B4B4B4", "#4D4D4D"), ("ChIP-seq", "ChIP-seq", "#2E7D5B", "#1F5540"), ("Raw Binding-BC", "Raw", "#D98C1F", "#8A5A14"), ("Imputed, unmasked", "Imputed", "#7B5EA7", "#4A3570")]; OD = f"{R}/m84_redo/out/chip_tfs"; os.makedirs(OD, exist_ok=True); Z = M8["Z"].astype(float); assert Z.shape == F.shape and len(GEN) == F.shape[1]; NAME = "chip_tfs_fold_change{}_all_genes_chip_raw_imputed_top2000"
O, L, SH = [], [], {}; fg, ax = plt.subplots(4, 5, figsize=(22, 19)); fg.subplots_adjust(left=.04, right=.995, top=.975, bottom=.04, hspace=.32, wspace=.22); ax.flat[19].axis("off")
for k, t in enumerate(o19):
    a = ax.flat[k]; i = list(TF).index(t); a.set_title(f"{t} knockdown", fontsize=17, loc="left", pad=8); a.axhline(1, color="#999999", lw=1, zorder=0); al = np.flatnonzero(OK[i]); assert np.isfinite(F[i, al]).all(); w3 = al[np.argsort(-F[i, al])[:3]]; off = w3[0] if F[i, w3[0]] - 1 > 2 * (F[i, w3[1]] - 1) else -1; sets, lab = [], []
    for j, (n, nm, c, ce) in enumerate(ARM):
        g = al if n is None else np.flatnonzero(LV[n][i]); assert OK[i, g].all(); y = F[i, g]; sets.append(g); lab.append(f"{nm}\n{len(g):,}"); nl = "All tested genes" if n is None else n.replace(",", "")
        if not len(y): a.text(j, .72, f"no\n{nm if n == 'ChIP-seq' else nm.lower()}\ndata", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=13, color="#555555"); L.append(f"{t}|{nl}|0|no list||"); continue
        if len(y) < 5: a.plot([j] * len(y), y, "o", ms=6, mfc=ce, mec="none"); a.text(j, .5, f"{len(y)} genes\nonly", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=13, color="#555555"); L.append(f"{t}|{nl}|{len(y)}|no box, fold changes " + " ".join(f"{v:.2f}" for v in y) + "||"); O.append(dict(TF=t, box=nl, genes=len(y), mean=y.mean())); continue
        q1, m, q3 = np.percentile(y, (25, 50, 75)); lo, hi = y[y >= q1 - 1.5 * (q3 - q1)].min(), y[y <= q3 + 1.5 * (q3 - q1)].max(); dl, dh = np.sort(y[y < lo]), np.sort(y[y > hi])
        a.bxp([dict(whislo=lo, q1=q1, med=m, q3=q3, whishi=hi, mean=y.mean(), fliers=y[((y < lo) | (y > hi)) & (g != off)])], positions=[j], widths=.56, patch_artist=True, manage_ticks=False, showmeans=True, boxprops=dict(facecolor=c, edgecolor=ce, lw=1.2), medianprops=dict(color="white", lw=2.4), whiskerprops=dict(lw=1.3, color=ce), capprops=dict(lw=1.3, color=ce), meanprops=dict(marker="x", ms=7.5, mec="black", mew=1.6), flierprops=dict(marker="o", ms=4, mfc=ce, mec="none", alpha=.75))
        O.append(dict(TF=t, box=nl, genes=len(y), mean=y.mean(), whisker_low=lo, Q1=q1, median=m, Q3=q3, whisker_high=hi, genes_below=len(dl), genes_above=len(dh), lowest=y.min(), highest=y.max())); f2 = lambda v: " ".join(dict.fromkeys(f"{x:.2f}" for x in v)); L.append(f"{t}|{nl}|{len(y)}|" + " ".join(f"{v:.3f}" for v in (y.mean(), lo, q1, m, q3, hi)) + f"|{f2(dl)}|{f2(dh)}|{len(dl)} low, {len(dh)} high")
    if off >= 0:
        b, u = a.get_ylim(); a.set_ylim(b, u + .09 * (u - b)); on = [j for j, g in enumerate(sets) if off in g]
        for j in on: a.annotate("", (j, 1.0), (j, .91), xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4, mutation_scale=16))
        a.text(max(on) + .14, .955, f"{GEN[off]} at {F[i, off]:.2f}", transform=a.get_xaxis_transform(), fontsize=13, color="#555555", va="center")
    a.set_xticks(range(4), lab, fontsize=13.5); a.set_xlim(-.6, 3.6); a.tick_params(axis="y", labelsize=13); [a.spines[z].set_visible(False) for z in ("top", "right")]
    if k % 5 == 0: a.set_ylabel("Fold change", fontsize=16)
    print("TOP", t, "|".join(f"{GEN[h]} {F[i, h]:.2f}" for h in w3), "off axis" if off >= 0 else "")
    SH[t] = pd.DataFrame({"gene": GEN[al], "fold change": F[i, al], "z": Z[i, al], **{f"in {x} top 2,000": np.where(LV[n][i, al], "yes", "no") if LV[n][i].any() else "no list" for n, x in (("ChIP-seq", "ChIP-seq"), ("Raw Binding-BC", "raw"), ("Imputed, unmasked", "imputed"))}}).sort_values("gene")
fg.savefig(f"{R}/m84_redo/plots/imputed_binding_input/{NAME.format('_boxes')}.png", dpi=250)
note = pd.DataFrame(dict(note=["Perturb-seq fold change after knockdown (all cells), one sheet per TF, one row per tested gene. Same values as the fold_change sheet of perturbseq_TF_by_gene_all_cells.xlsx.", "Lists: strength top 2,000 per TF, or all genes with any signal if there are fewer. Imputed = unmasked version.", "ZNF768 has no unmasked imputed version. SETDB1 raw has 2 genes.", "boxes sheet: whiskers reach the last gene within 1.5 x the box height; genes_below and genes_above are the dots."]))
with pd.ExcelWriter(f"{OD}/{NAME.format('')}.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("boxes", pd.DataFrame(O)), *SH.items()):
        d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[y[0].column_letter], "width", 130 if n == "notes" else 22) for y in ws.iter_cols(max_row=1)]
        if n in SH: ws.auto_filter.ref = ws.dimensions
print("@@SIX"); print("\n".join(L)); print("done")
