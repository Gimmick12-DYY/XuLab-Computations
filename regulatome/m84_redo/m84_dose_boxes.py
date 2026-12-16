# m84 (SPEC.md, "Boxes with sgRNA dose"), step 2: both box plots and the workbook with the dose fold change; the binary one beside it in the tables. Same lists, same random draws and same drawing as m84_boxes_chip_ours_random.py and m84_boxes_all_genes.py.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_boxes_chip_ours_random.py").read(); s = s[:s.index("D1, B1_ = run(")]
for a, b in (("assert q.min() >= .72 and q.max() <= 1.4; ", ""), ("tk = [2 ** -.5, 2 ** -.25, 1, 2 ** .25, 2 ** .5]", "tk = TK"), ("a.set_ylim(2 ** -.5, 2 ** .5); logax(a.yaxis, .7, 1.42, tk)", "a.set_ylim(2 ** -YE, 2 ** YE); logax(a.yaxis, 2 ** -YE * .99, 2 ** YE * 1.01, tk)")): assert s.count(a) == 1, a; s = s.replace(a, b)
exec(s); from scipy.stats import spearmanr, rankdata
Q = np.load(f"{R}/m84_redo/out/sgrna_dose/dose_model.npz", allow_pickle=True); assert (Q["tfs"].astype(str) == np.array(TF)).all(); FB, TB, FA, ZA = F, T, 2.0 ** Q["lfc"].astype(float), np.abs(Q["z"]) >= 2.5; big = lambda f: (f >= 1.25) | (f <= .8); I19 = I; TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; I10 = [list(TF).index(t) for t in TEN]; LO = LS["binding_bc"]["top 1,000"]; OUT = {}
for nm, I in (("19", I19), ("10", I10)):
    for rd, f_, z_ in (("dose", FA, ZA), ("binary", FB, TB)):
        for sh, m in (("z", z_), ("1.25x", big(f_))): F, T = f_, m; OUT[nm, rd, sh] = run(CM, LO, OK, 20262000)
old = pd.read_excel(f"{OUTD}/fold_change_boxes_chip_ours_random.xlsx"); new = OUT["19", "binary", "z"][0]; assert np.allclose(old["CV"], new["CV"], atol=1e-4) and np.allclose(old["share"], new["share"], atol=1e-4); print("binary numbers and random draws as in the delivered table")
D1, B1_ = OUT["19", "dose", "z"]; x = new[(new.set == "ChIP-seq") & ~new.TF.str.startswith("All")].sort_values("CV", ascending=False); od = list(x.TF); q = D1[["p5", "p95"]].values; YE = 1.05 * np.abs(np.log2(q)).max(); TK = [2 ** -.5, 2 ** -.25, 1, 2 ** .25, 2 ** .5] if YE < .75 else [.25, .5, 2 ** -.5, 1, 2 ** .5, 2, 4]; TK = [v for v in TK if abs(np.log2(v)) <= YE]; print("plot A, whiskers", q.min(), q.max()); fig(D1, B1_, od, ["ChIP-seq links", "Our links", "Random genes"], "fold_change_boxes_chip_ours_random_link_lists_sgRNA_dose")
def join(nm):
    o = None
    for rd in ("dose", "binary"):
        a = OUT[nm, rd, "z"][0]; b = OUT[nm, rd, "1.25x"][0]; a = a[[c for c in a if not c.startswith("same_")]].rename(columns=lambda c: c.replace("share", "z2p5_pct")); b = b[[c for c in b if "share" in c and not c.startswith("same_")]].rename(columns=lambda c: c.replace("share", "over_1p25x_pct")); a = pd.concat([a, b], axis=1); a.columns = [c if c in ("TF", "set", "genes") else f"{rd}_{c}" for c in a]; o = a if o is None else o.merge(a, on=["TF", "set", "genes"], validate="1:1")
    return o
r = lambda v, k=3: "-" if not np.isfinite(v) else (f"{v:.{k}f}"[1:] if f"{v:.{k}f}".startswith("0.") else f"{v:.{k}f}"); J19, J10 = join("19"), join("10"); print("@@PLOT A dose: TF | set n: q5 q25 q50 q75 q95; cv")
for t in list(dict.fromkeys(D1.TF)): print(t, "|", " | ".join(f"{k} {int(w.genes)}: " + " ".join(r(w[p]) for p in ("p5", "p25", "p50", "p75", "p95")) + f"; {r(w.CV)}" for k, w in zip("COR", (D1[(D1.TF == t) & (D1.set == s_)].iloc[0] for s_ in ("ChIP-seq", "ours", "random")))))
print("@@SUMMARY: set | CV, over 1.25x %, z %; random: median (95 % range)")
for nm, J in (("19", J19), ("10", J10)):
    g = J[J.TF.str.startswith("All")].set_index("set")
    for rd in ("dose", "binary"):
        for k in ("ChIP-seq", "ours"): w = g.loc[k]; print(nm, "TFs", rd, k, int(w.genes), r(w[f"{rd}_CV"]), r(w[f"{rd}_over_1p25x_pct"], 2), r(w[f"{rd}_z2p5_pct"], 2))
        w = g.loc["random"]; print(nm, "TFs", rd, "random", "; ".join(f"{r(w[f'{rd}_draws_{m}_median'], k)} ({r(w[f'{rd}_draws_{m}_low'], k)}-{r(w[f'{rd}_draws_{m}_high'], k)})" for m, k in (("CV", 3), ("over_1p25x_pct", 2), ("z2p5_pct", 2))))
print("@@OUTSIDE the plain random range, single TFs")
for rd in ("dose", "binary"):
    for m in ("CV", "over_1p25x_pct", "z2p5_pct"):
        for k in ("ChIP-seq", "ours"):
            hi, lo = [], []
            for t in od: a = J19[(J19.TF == t) & (J19.set == k)].iloc[0][f"{rd}_{m}"]; w = J19[(J19.TF == t) & (J19.set == "random")].iloc[0]; (hi if a > w[f"{rd}_draws_{m}_high"] else lo if a < w[f"{rd}_draws_{m}_low"] else []).append(t)
            print(rd, m, k, "above", len(hi), hi, "below", len(lo), lo)
b = open(f"{R}/m84_redo/m84_boxes_all_genes.py").read()
for x_, y_ in (('F = 2.0 ** P["lfc"].astype(float); Z = np.abs(np.nan_to_num(M["Z"]))', 'F = FA; Z = ZABS'), ('KF = 2.0 ** K["lfc"].astype(float)', 'KF = 2.0 ** FAKE; K = {"share_z2p5": FSH, "cells": K["cells"]}'), ('D.round(4).to_excel(f"{O}/fold_change_boxes_all_genes_per_tf.xlsx", index=False)', 'pass'), ("[2 ** -1, 2 ** -.5, 2 ** -.25, 1, 2 ** .25, 2 ** .5, 2]", "([2 ** -.5, 2 ** -.25, 1, 2 ** .25, 2 ** .5] if e < .75 else [.25, .5, 2 ** -.5, 1, 2 ** .5, 2, 4])"), ("fold_change_boxes_all_genes_per_tf.png", "fold_change_boxes_all_genes_per_tf_sgRNA_dose.png")): assert b.count(x_) == 1, x_; b = b.replace(x_, y_)
ns = dict(FA=FA, ZABS=np.abs(Q["z"]), FAKE=Q["fake_lfc"].astype(float), FSH=Q["fake_share_z"]); exec(b, ns); DB = ns["D"]; print("@@PLOT B dose: TF cells: q5 q25 q50 q75 q95; cv; control cv")
for w in DB.itertuples(): print(f"{w.TF} {w.cells}: " + " ".join(r(getattr(w, p)) for p in ("p5", "p25", "p50", "p75", "p95")) + f"; {r(w.CV)}; {r(w.control_CV)}")
sc = np.array([spearmanr(FA[i, OK[i]], FB[i, OK[i]])[0] for i in range(len(TF))]); bo = pd.read_excel(f"{OUTD}/fold_change_boxes_all_genes_per_tf.xlsx").set_index("TF"); DB = DB.set_index("TF"); W = DB[["cells", "genes"]].join(DB.drop(columns=["cells", "genes", "ChIP_seq", "FDR_50_targets"]).add_prefix("dose_")).join(bo.drop(columns=["cells", "genes", "ChIP_seq", "FDR_50_targets"]).add_prefix("binary_")); W["spearman_dose_binary"] = pd.Series(sc, index=TF); print("Spearman of dose and binary fold change over genes: median", np.median(sc), "range", sc.min(), sc.max()); print(", ".join(f"{t} {r(v, 2)}" for t, v in zip(TF, sc)))
for nm in ("dose", "binary"): x = W[W.index.isin(TF)]; print(nm, "CV over control, median", (x[f"{nm}_CV"] / x[f"{nm}_control_CV"]).median(), "TFs above all 20 control draws", int((x[f"{nm}_CV"] > x[f"{nm}_control_CV_max"]).sum()), "1.2x or more:", list(x.index[x[f"{nm}_CV"] / x[f"{nm}_control_CV"] >= 1.2]))
free = OK.all(0); n_ = lambda X: (lambda y: y / np.sqrt((y ** 2).sum(1, keepdims=True)))((lambda y: y - y.mean(1, keepdims=True))(rankdata(X[:, free], axis=1))); off = ~np.eye(len(TF), dtype=bool); print("mean Spearman between different TFs: dose", (n_(FA) @ n_(FA).T)[off].mean(), "binary", (n_(FB) @ n_(FB).T)[off].mean(), "fake knockdowns, dose", (lambda y: (n_(y) @ n_(y).T)[off].mean())(Q["fake_lfc"][0]))
with pd.ExcelWriter(f"{OUTD}/fold_change_sgRNA_dose.xlsx", engine="openpyxl") as w: J19.round(4).to_excel(w, sheet_name="link_lists_19_TFs", index=False); J10.round(4).to_excel(w, sheet_name="link_lists_10_FDR_TFs", index=False); W.round(4).reset_index().to_excel(w, sheet_name="all_genes_77_TFs", index=False); pd.read_csv(f"{R}/m84_redo/out/sgrna_dose/own_gene.tsv", sep="\t").round(5).to_excel(w, sheet_name="own_gene_check", index=False)
print("done all")
