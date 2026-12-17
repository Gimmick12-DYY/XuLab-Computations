# m84 (SPEC.md, "Six repressor TFs, one panel each"): fold-change box plots of raw, imputed and ChIP-seq linked genes for six TFs.
import sys; sys.argv = ["x", "top2000"]; s7_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_boxes.py").read(); exec(s7_[:s7_.index("\nOUT, BX = [], {}\n")]); exec(next(l for l in s7_.split("\n") if l.startswith("RG = ")).split("; st = ")[0])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
SIX = ["EZH2", "MTF2", "HP1", "SETDB1", "ZNF282", "ZNF777"]; ARM = [("Raw Binding-BC", "Raw", "#D98C1F", "#F0CC98"), ("Imputed, unmasked", "Imputed", "#7B5EA7", "#CCBFE0"), ("ChIP-seq", "ChIP-seq", "#2E7D5B", "#A9CDBB")]; OD = f"{R}/m84_redo/out/six_tfs"; os.makedirs(OD, exist_ok=True); name = "fold_change_boxes_strength_top2000_six_TFs_raw_imputed_unmasked_chip"; GN = next((np.asarray(v).astype(str) for v in (globals().get("genes"), globals().get("GENES"), globals().get("G"), globals().get("gene")) if v is not None and len(np.shape(v)) == 1 and len(v) == F.shape[1]), None); print("gene names", GN is not None)
O, GL = [], []; fg, ax = plt.subplots(2, 3, figsize=(15, 11)); fg.subplots_adjust(left=.125, right=.985, top=.91, bottom=.06, hspace=.5, wspace=.2)
for k, t in enumerate(SIX):
    a = ax.flat[k]; i = list(TF).index(t); tr = a.get_xaxis_transform(); a.set_title(t, fontsize=17, fontweight="bold", pad=62); a.axhline(1, color="#777777", lw=.8, ls=(0, (4, 3)), zorder=0)
    for j, (n, lab, c1, c2) in enumerate(ARM):
        g = np.flatnonzero(LV[n][i]); pair = [("linked, knockdown", F[i, g], c1), ("random, control cells", FK[0, i, RG[0, i][:len(g)]], c2)]
        if not len(g): a.text(j, .5, "no data", transform=tr, ha="center", va="center", fontsize=12, color="#777777")
        for s, (w, y, c) in enumerate(pair):
            x = j + (-.2, .2)[s]; a.text(x, (1.145, 1.065)[0], f"{len(y):,}" if len(y) else "–", transform=tr, ha="center", fontsize=11); a.text(x, 1.065, f"{cv(y):.3f}" if len(y) >= 5 else "–", transform=tr, ha="center", fontsize=11)
            if len(y) >= 5:
                q1, m, q3 = np.percentile(y, (25, 50, 75)); lo, hi = y[y >= q1 - 1.5 * (q3 - q1)].min(), y[y <= q3 + 1.5 * (q3 - q1)].max(); out = y[(y < lo) | (y > hi)]
                a.boxplot([y], positions=[x], widths=.34, whis=1.5, patch_artist=True, manage_ticks=False, boxprops=dict(facecolor=c, edgecolor="black", lw=.8), medianprops=dict(color="black", lw=1.3), whiskerprops=dict(lw=.9), capprops=dict(lw=.9), flierprops=dict(marker="o", ms=3, mfc=c, mec=c1, mew=.4))
            else: q1 = m = q3 = lo = hi = np.nan; out = y; a.plot([x] * len(y), y, "o", ms=5, mfc=c, mec=c1, mew=.6)
            O.append(dict(TF=t, binding=n, box=w, genes=len(y), whisker_low=lo, Q1=q1, median=m, Q3=q3, whisker_high=hi, lowest=y.min() if len(y) else np.nan, highest=y.max() if len(y) else np.nan, dots=len(out), CV=cv(y) if len(y) >= 5 else np.nan, share_above_1_pct=100 * (y > 1).mean() if len(y) else np.nan))
        if GN is not None: GL += [dict(TF=t, binding=n, gene=GN[h], fold_change=F[i, h]) for h in g]
    a.set_xticks(range(3), [r[1] for r in ARM], fontsize=14); a.set_xlim(-.5, 2.5); a.tick_params(axis="y", labelsize=12); [a.spines[z].set_visible(False) for z in ("top", "right")]
    if k % 3 == 0: a.set_ylabel("Fold change", fontsize=14); [a.text(-.6, h, l, transform=tr, ha="right", fontsize=11) for h, l in ((1.145, "Genes"), (1.065, "CV"))]
fg.legend(handles=[matplotlib.patches.Patch(facecolor=c, edgecolor="black", lw=.8, label=l) for c, l in (("#666666", "Linked genes, knockdown"), ("#D0D0D0", "Random genes, control cells"))], loc="upper right", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(.99, 1.0))
fg.savefig(f"{R}/m84_redo/plots/imputed_binding_input/{name}.png", dpi=300); D = pd.DataFrame(O); note = pd.DataFrame(dict(note=["Strength top 2,000 per TF (all genes with any signal if fewer), both directions. Imputed = unmasked version.", "linked, knockdown: fold change of the listed genes in the TF's knockdown. random, control cells: as many random tested genes in as many non-targeting control cells of the same lanes, draw 1 of 20.", "Whiskers reach the last gene within 1.5 x IQR; genes beyond are dots. CV = SD / mean. Fewer than 5 genes: no box."]))
with pd.ExcelWriter(f"{OD}/{name}.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("boxes", D), ("linked_genes", pd.DataFrame(GL))):
        if len(d): d.round(4).to_excel(w, sheet_name=n, index=False); [setattr(w.sheets[n].column_dimensions[y[0].column_letter], "width", 120 if n == "notes" else 18) for y in w.sheets[n].columns]
print("@@SIX"); print(D.round(3).to_csv(sep="|", index=False))
i = list(TF).index("SETDB1"); h = np.argsort(-np.where(OK[i], np.nan_to_num(F[i]), 0))[:3]; print("SETDB1 top", [(GN[x] if GN is not None else x, round(float(F[i, x]), 2)) for x in h]); print("done")
