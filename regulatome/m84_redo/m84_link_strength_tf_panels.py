# m84 (SPEC.md, "Added: the 19-TF figure with a minimum link strength"): as m84_peak_regions_tf_panels.py, lists with a floor on the link strength. usage: fig (figures and lines: ChIP-seq, raw, imputed) | mix (lines of raw peaks with imputed signal, workbook with all lists)
import sys; WHAT_ = sys.argv[1]; assert WHAT_ in ("fig", "mix"); sys.argv = ["x", "top2000"]; s7_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_boxes.py").read(); exec(s7_[:s7_.index("\nOUT, BX = [], {}\n")])
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.patches import Patch
o19 = "EZH2 WIZ MLX ZNF644 MBD3 ZIC2 SETDB1 RELA HP1 CTCF ZNF143 ZNF282 PCGF6 RBPJ FOXK1 ZBTB7A MAZ ZNF768 ZNF777".split(); assert sorted(o19) == sorted(TF[i] for i in I19); OB = f"{R}/m84_redo/out/binding_histone"; PI = f"{R}/m84_redo/plots/binding_histone"; Z = M8["Z"].astype(float)
SRCS = [("ChIP-seq", "raw", "chip"), ("raw, standard peaks", "raw", "std"), ("raw, q 0.05 peaks", "raw", "own"), ("imputed, standard peaks", "imp", "impstd"), ("imputed, q 0.05 peaks", "imp", "impq")] + ([("raw standard peaks, imputed signal", "mix", "stdI"), ("raw q 0.05 peaks, imputed signal", "mix", "ownI")] if WHAT_ == "mix" else [])
ZZ = {m: np.load(f"{OB}/lists_link_strength_six_{m}.npz", allow_pickle=True) for m in {x[1] for x in SRCS}}; assert all((q["tfs"].astype(str) == np.array(TF)).all() and (q["genes"].astype(str) == GEN).all() for q in ZZ.values())
LL = {(n, dn): ZZ[m][f"{s_}|ac|{dn}"] & OK for dn in ("5 kb", "10 kb", "20 kb") for n, m, s_ in SRCS}; C6 = pd.concat([pd.read_csv(f"{OB}/link_strength_six_per_TF_{m}.tsv", sep="\t") for m in ZZ]); C6 = C6[C6.mark == "x H3K27ac"]
assert all(C6[C6["rule"] == dn].groupby("TF").size().max() <= len(SRCS) for dn in ("5 kb", "10 kb", "20 kb")); BR = []
def lines(title, L, src=None, dn=None):
    print(f"\n## {title}")
    for t in o19:
        i = list(TF).index(t); y = F[i, np.flatnonzero(L[i])]; rec = dict(minimum_link_strength=dn or "all tested genes", source=src or "all tested genes", TF=t, genes=len(y)); BR.append(rec)
        if not len(y): print(t, "NODATA" if t == "ZNF768" and src and "imputed" in src else "NONE"); continue
        rec.update(mean=y.mean(), lowest=y.min(), highest=y.max())
        if len(y) < 5: print(t, "POINTS", len(y), *[f"{v:.2f}" for v in sorted(y)]); continue
        q1, m, q3 = np.percentile(y, (25, 50, 75)); lo, hi = y[y >= q1 - 1.5 * (q3 - q1)].min(), y[y <= q3 + 1.5 * (q3 - q1)].max(); d, u = y[y < lo], y[y > hi]; rec.update(whisker_low=lo, Q1=q1, median=m, Q3=q3, whisker_high=hi, genes_below=len(d), genes_above=len(u))
        print(t, len(y), *[f"{v:.3f}" for v in (lo, q1, m, q3, hi, y.mean())], f"{d.min():.2f}" if len(d) else "-", f"{u.max():.2f}" if len(u) else "-", f"{len(d)}/{len(u)}")
print("@@LINES"); lines("All tested genes", OK) if WHAT_ == "fig" else None
for dn in ("5 kb", "10 kb", "20 kb"):
    for n, m, s_ in SRCS:
        if (m == "mix") == (WHAT_ == "mix"): lines(f"{dn}, {n}", LL[n, dn], n, dn)
print("@@END")
if WHAT_ == "mix":
    BR.clear(); import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        lines("all", OK); [lines("", LL[n, dn], n, dn) for dn in ("5 kb", "10 kb", "20 kb") for n, _, _ in SRCS]
    SH = {}
    for t in o19: i = list(TF).index(t); al = np.flatnonzero(OK[i]); SH[t] = pd.DataFrame({"gene": GEN[al], "fold change": F[i, al], "z": Z[i, al], **{f"{n}, {dn}": np.where(m[i, al], "yes", "no") for (n, dn), m in LL.items()}}).sort_values("gene")
    note = pd.DataFrame(dict(note=["Fold change after the knockdown (all cells), one sheet per TF, one row per tested gene, and the lists that contain it.", "Lists: all linked genes, up to 2 Mb. A link counts when sqrt(peak strength x H3K27ac) x contact is at least that of a typical peak at 5, 10 or 20 kb from a gene. No share, no top-N.", "Typical peak = median activity over all peaks of all TFs of the source. For raw peaks with imputed signal it is that of the raw peaks.", "Imputed = unmasked version, no file for ZNF768. Standard = p < 1e-5 and q < 1e-2.", "boxes sheet: whiskers reach the last gene within 1.5 x the box height; genes_below and genes_above are the dots. No box under 5 genes."]))
    with pd.ExcelWriter(f"{OB}/chip_tfs_fold_change_all_genes_minimum_link_strength_5_10_20kb.xlsx", engine="openpyxl") as w:
        for n, d in (("notes", note), ("boxes", pd.DataFrame(BR)), *SH.items()): d.round(4).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[y[0].column_letter], "width", 150 if n == "notes" else 20) for y in ws.iter_cols(max_row=1)]
    print("done"); sys.exit(0)
COLS = [("All", "All tested genes", "#B4B4B4", "#4D4D4D"), ("ChIP", "ChIP-seq list", "#2E7D5B", "#1F5540"), ("Raw", "Our raw data list", "#D98C1F", "#8A5A14"), ("Imp.", "Our imputed list", "#7B5EA7", "#4A3570")]; O = []
for dn, fn in (("5 kb", "5kb"), ("10 kb", "10kb"), ("20 kb", "20kb")):
    for pn, pk, ra, im in (("standard peaks", "standard_peaks", "raw, standard peaks", "imputed, standard peaks"),):
        fg, ax = plt.subplots(5, 4, figsize=(16, 23)); fg.subplots_adjust(left=.055, right=.99, top=.98, bottom=.03, hspace=.45, wspace=.3); print(f"@@FIG {dn}, {pn}")
        for k, t in enumerate(o19):
            a = ax.flat[k]; i = list(TF).index(t); a.set_title(f"{t} knockdown", fontsize=17, loc="left", pad=8); a.axhline(1, color="#999999", lw=1, zorder=0); al = np.flatnonzero(OK[i]); assert np.isfinite(F[i, al]).all(); w3 = al[np.argsort(-F[i, al])[:2]]; off = w3[0] if F[i, w3[0]] - 1 > 2 * (F[i, w3[1]] - 1) else -1; sets, lab = [], []
            for j, ((nm, ful, c, ce), key) in enumerate(zip(COLS, (None, "ChIP-seq", ra, im))):
                g = al if key is None else np.flatnonzero(LL[key, dn][i]); y = F[i, g]; sets.append(g); lab.append(nm if key is None else f"{nm}\n{len(g):,}"); rec = dict(distance=dn, peaks=pn, TF=t, box=ful, genes=len(y)); O.append(rec)
                if not len(y): a.text(j, .72, "no\nimputed\ndata" if t == "ZNF768" and j == 3 else "no\nlinked\ngenes", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=13, color="#555555"); print(f"{t}|{nm}|0|none"); continue
                rec.update(mean=y.mean(), lowest=y.min(), highest=y.max())
                if len(y) < 5: a.plot([j] * len(y), y, "o", ms=6, mfc=ce, mec="none"); a.text(j, .72, f"{len(y)} gene{'s' if len(y) > 1 else ''}\nonly", transform=a.get_xaxis_transform(), ha="center", va="center", fontsize=13, color="#555555"); print(f"{t}|{nm}|{len(y)}|points " + " ".join(f"{v:.2f}" for v in y)); continue
                q1, m, q3 = np.percentile(y, (25, 50, 75)); lo, hi = y[y >= q1 - 1.5 * (q3 - q1)].min(), y[y <= q3 + 1.5 * (q3 - q1)].max(); dl, dh = np.sort(y[y < lo]), np.sort(y[y > hi]); rec.update(whisker_low=lo, Q1=q1, median=m, Q3=q3, whisker_high=hi, genes_below=len(dl), genes_above=len(dh))
                a.bxp([dict(whislo=lo, q1=q1, med=m, q3=q3, whishi=hi, mean=y.mean(), fliers=y[((y < lo) | (y > hi)) & (g != off)])], positions=[j], widths=.56, patch_artist=True, manage_ticks=False, showmeans=True, boxprops=dict(facecolor=c, edgecolor=ce, lw=1.2), medianprops=dict(color="white", lw=2.4), whiskerprops=dict(lw=1.3, color=ce), capprops=dict(lw=1.3, color=ce), meanprops=dict(marker="x", ms=7.5, mec="black", mew=1.6), flierprops=dict(marker="o", ms=4, mfc=ce, mec="none", alpha=.75))
                if key is not None or dn == "5 kb": f2 = lambda v: " ".join(dict.fromkeys(f"{x:.2f}" for x in v)); print(f"{t}|{nm}|{len(y)}|" + " ".join(f"{v:.3f}" for v in (lo, q1, m, q3, hi, y.mean())) + f"|{len(dl)} low: {f2(dl)}|{len(dh)} high: {f2(dh)}")
            if off >= 0:
                b, u = a.get_ylim(); a.set_ylim(b, u + .09 * (u - b)); on = [j for j, g in enumerate(sets) if off in g]
                for j in on: a.annotate("", (j, 1.0), (j, .91), xycoords=("data", "axes fraction"), textcoords=("data", "axes fraction"), arrowprops=dict(arrowstyle="-|>", color="#555555", lw=1.4, mutation_scale=16))
                a.text(next((j for j in on if j < 2 and j + 1 not in on), max(on)) + .14, .955, f"{GEN[off]} at {F[i, off]:.2f}", transform=a.get_xaxis_transform(), fontsize=13, color="#555555", va="center")
            a.set_xticks(range(4), lab, fontsize=13.5); a.set_xlim(-.6, 3.6); a.tick_params(axis="y", labelsize=13); [a.spines[z].set_visible(False) for z in ("top", "right")]
            if k % 4 == 0: a.set_ylabel("Fold change", fontsize=16)
        a = ax.flat[19]; a.axis("off"); a.legend(handles=[Patch(facecolor=c, edgecolor=ce, label=ful) for _, ful, c, ce in COLS], loc="upper left", frameon=False, fontsize=15, handlelength=1.1, handleheight=1.1, borderaxespad=0); a.text(0, .38, f"Minimum link strength:\ntypical peak at {dn}\nPeaks: p < 1e-5, q < 1e-2\nNumber: genes in list\nCross: mean", transform=a.transAxes, fontsize=14, color="#555555", va="top", linespacing=1.5); fg.savefig(f"{PI}/chip_tfs_fold_change_boxes_minimum_link_strength_typical_peak_at_{fn}_standard_peaks.png", dpi=180); plt.close(fg)
print("done")
