# m84 (SPEC.md, "Added: ChIP-seq, raw, imputed and random genes in one box plot"), step 2: fold change boxes of the 19 TFs; random genes are measured in non-targeting control cells; CV, peaks used and genes linked above the boxes.
src_q = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_p2_tf_panels.py").read(); exec(src_q[:src_q.index("SRCS = [(")]); from matplotlib import font_manager; import glob; [font_manager.fontManager.addfont(x) for x in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf")]; plt.rcParams["font.family"] = "Arial"
P = np.load(f"{OB}/lists_original_abc_P2.npz", allow_pickle=True); Q = np.load(f"{OB}/lists_original_abc_P2_imputed_unmasked_standard_peaks.npz", allow_pickle=True)
for z in (P, Q): assert (z["tfs"].astype(str) == np.array(TF)).all() and (z["genes"].astype(str) == GEN).all()
OD = "EZH2 MLX WIZ ZNF644 MBD3 ZIC2 RELA HP1 SETDB1 CTCF ZNF282 ZNF143 ZNF777 PCGF6 RBPJ FOXK1 ZNF768 MAZ ZBTB7A".split(); assert sorted(OD) == sorted(o19); tl = list(TF); NR = 1000; ALL = "All 19 TFs"; T_ = [ALL] + OD; x = np.r_[0, np.arange(19) + 1.35]
S = [("ChIP-seq", "chip", P["chipP2|P"] & OK, "#2E7D5B", "#1F5A41"), ("Our data", "std", P["stdP2|P"] & OK, "#D98C1F", "#8A5710"), ("Imputed", "impstd", Q["impstdP2|P"] & OK, "#7B5EA7", "#5A437E")]; GY, GT = "#9A9A9A", "#5E5E5E"
PK = pd.read_csv(f"{OB}/peaks_used_original_abc_P2.tsv", sep="\t").set_index(["source", "TF"]).peaks; B, N, K, CVS = {}, {}, {}, {}
for n, s, L, _, _ in S:
    for t in OD: B[n, t] = F[tl.index(t), np.flatnonzero(L[tl.index(t)])]; K[n, t] = int(PK[s, t]) if not (s == "impstd" and t == "ZNF768") else None
    B[n, ALL] = np.concatenate([B[n, t] for t in OD]); K[n, ALL] = sum(K[n, t] or 0 for t in OD)
R20 = {t: [FK[d, tl.index(t), RG[d, tl.index(t)][:NR]] for d in range(20)] for t in OD}; R20[ALL] = [np.concatenate([R20[t][d] for t in OD]) for d in range(20)]; B.update({("Random genes", t): R20[t][0] for t in T_}); assert all(len(R20[t][0]) == NR and np.isfinite(R20[t]).all() for t in OD)
A = [(n, c, d) for n, _, _, c, d in S] + [("Random genes", GY, GT)]; cvt = lambda v: f"{cv(v):.3f}"[1:] if len(v) >= 5 else "–"
f, a = plt.subplots(figsize=(19, 10)); f.subplots_adjust(left=.118, right=.993, top=.665, bottom=.15); tr = a.get_xaxis_transform(); lo, hi = [], []
for j, (n, c, d) in enumerate(A):
    for t, u in zip(T_, x):
        v, u = B[n, t], u + (j - 1.5) * .215
        if len(v) < 5: a.plot([u] * len(v), v, "o", ms=4, color=c, mew=0, zorder=3); continue
        p = np.percentile(v, (5, 25, 50, 75, 95)); lo.append(p[0]); hi.append(p[4]); a.plot([u, u], [p[0], p[4]], color=c, lw=1.8, solid_capstyle="butt", zorder=2); a.add_patch(plt.Rectangle((u - .09, p[1]), .18, p[3] - p[1], facecolor=c, lw=0, zorder=3)); a.plot([u - .09, u + .09], [p[2]] * 2, color="white", lw=1.8, solid_capstyle="butt", zorder=4)
a.axhline(1, color="#444444", lw=1, zorder=1); a.axvline(.68, color="#BBBBBB", lw=1); a.set_yscale("log"); a.set_ylim(min(lo) * .975, max(hi) * 1.02); tk = [v for v in (.6, .7, .8, .9, 1, 1.1, 1.2, 1.3, 1.4, 1.5) if min(lo) * .975 <= v <= max(hi) * 1.02]; a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(tk)); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}" if abs(v - 1) > .01 else "1"))
a.set_xlim(-.6, x[-1] + .6); a.set_xticks(x, T_, fontsize=14, rotation=45, ha="right", rotation_mode="anchor"); a.tick_params(axis="x", length=0); a.tick_params(axis="y", labelsize=13, width=1.2, length=6); a.set_ylabel("Fold change after knockdown", fontsize=16); [a.spines[k].set_visible(False) for k in ("top", "right")]; [a.spines[k].set_linewidth(1.3) for k in ("left", "bottom")]
y = 1.035; num = lambda v: "–" if v is None else f"{v:,}"
for h, rows_ in (("Genes linked", [(n, d, lambda t, n=n: num(None if K.get((n, t)) is None else len(B[n, t]))) for n, _, d in A[:3]] + []), ("Peaks used", [(n, d, lambda t, n=n: num(K[n, t])) for n, _, d in A[:3]]), ("CV", [(n, d, lambda t, n=n: cvt(B[n, t])) for n, _, d in A])):
    for n, d, g in rows_[::-1]:
        a.text(-.68, y, f"{h}, {n[0].lower() + n[1:] if n != 'ChIP-seq' else n}", transform=tr, ha="right", va="center", fontsize=12.5, color=d); [a.text(u, y, g(t), transform=tr, ha="center", va="center", fontsize=12.5, color=d, fontweight="bold" if t == ALL else "normal") for t, u in zip(T_, x)]; y += .042
    y += .018
f.legend([plt.Rectangle((0, 0), 1, 1, color=c) for _, c, _ in A], ["ChIP-seq", "Our data", "Imputed", "Random genes, control cells"], frameon=False, ncol=4, loc="lower center", fontsize=15, bbox_to_anchor=(.55, .005), columnspacing=2.5, handlelength=2.2)
FN = "fold_change_boxes_published_ABC_score_chip_raw_imputed_unmasked_random_genes_in_control_cells_standard_peaks"; f.savefig(f"{PI}/{FN}.png", dpi=200); plt.close(f)
rec = []
for t in T_:
    for n, _, _ in A: v = B[n, t]; w = np.percentile(v, (5, 25, 50, 75, 95)) if len(v) else [np.nan] * 5; r = dict(TF=t, box=n, peaks_used=K.get((n, t)), genes=len(v), CV=cv(v) if len(v) >= 5 else np.nan, **dict(zip(("p5", "Q1", "median", "Q3", "p95"), w))); cs = [cv(q) for q in R20[t]]; r.update(CV_lowest_of_20_draws=min(cs), CV_highest_of_20_draws=max(cs)) if n == "Random genes" else None; rec.append(r)
D = pd.DataFrame(rec); note = pd.DataFrame(dict(note=["Links: published ABC score of 0.02 or more; sites = candidate elements plus the TF's own peaks; a link needs a peak of the TF in the site.", "Peaks: ChIP-seq as published; our data and the imputed data at p < 1e-5 and q < 1e-2. Imputed = the unmasked version, 1 kb peaks. peaks_used = peaks put into the score, overlapping ones merged.", "Random genes: 1,000 random tested genes per TF, fold change in as many non-targeting control cells as the knockdown has, same lanes, against the remaining control cells. Draw 1 of 20 in the plot.", "Boxes: quartiles, whiskers 5 to 95 %. CV = SD / mean. Under 5 genes: dots, no CV. ZNF768 has no imputed data.", "All 19 TFs pools the genes of all TFs; peaks are the sum."]))
with pd.ExcelWriter(f"{OB}/{FN}.xlsx", engine="openpyxl") as w:
    for n, d in (("notes", note), ("boxes", D)): d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[c[0].column_letter], "width", 150 if n == "notes" else 18) for c in ws.iter_cols(max_row=1)]
print("@@BOX"); print(D.round(3).to_csv(sep="|", index=False)); print("done")
