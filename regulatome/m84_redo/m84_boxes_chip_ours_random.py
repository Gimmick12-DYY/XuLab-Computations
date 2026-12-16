# m84 (SPEC.md, "Boxes: ChIP-seq, ours, random"): fold change of the ChIP-seq genes, our genes and random genes side by side (plain random; random genes of the same expression in the table), 19 TFs; top 1,000 link lists.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); exec(s[:s.index("def test(")]); import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; import glob; [fm.fontManager.addfont(p) for p in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf")]; plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False})
b_ = open(f"{R}/m84_redo/m84_fold_change_boxes.py").read(); exec("\n".join(l for l in b_.split("\n") if l.startswith(("def bx(", "def logax("))))
_p = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True); assert (_p["tfs"].astype(str) == np.array(TF)).all(); F = 2.0 ** _p["lfc"].astype(float)
I = [tl.index(t) for t in CH]; cv = lambda v, ax=None: np.std(v, axis=ax, ddof=1) / np.mean(v, axis=ax); GN, OR, GR = "#2E7D5B", "#D98C1F", "#9A9A9A"; OUTD = f"{R}/m84_redo/out/fold_change_distribution"; PL = f"{R}/m84_redo/plots/stage1_z2p5/fold_change_distribution/chip_positive_control"; os.makedirs(PL, exist_ok=True)
def matched(i, l, q, rng):  # ND sets with the expression bins of list l
    o = []
    for b in range(NB):
        n = int((l & (BIN[i] == b)).sum()); w = np.flatnonzero(q & (BIN[i] == b))
        if n: assert len(w) >= n, (TF[i], b, n, len(w)); o.append(w[np.argpartition(rng.random((ND, len(w))), n - 1, axis=1)[:, :n]])
    return np.concatenate(o, 1)
def plain(l, q, rng): w = np.flatnonzero(q); n = int(l.sum()); return np.array([rng.choice(w, n, replace=False) for _ in range(ND)])
def line(t, n, v, z): d = dict(TF=t, set=n, genes=len(v)); d.update(zip(("p5", "p25", "p50", "p75", "p95"), np.percentile(v, (5, 25, 50, 75, 95)) if len(v) else [np.nan] * 5)); d.update(CV=cv(v) if len(v) > 1 else np.nan, SD_log2=np.std(np.log2(v), ddof=1) if len(v) > 1 else np.nan, share=100 * z.mean() if len(v) else np.nan); return d
def rg_(d, k, v, z):
    for n, x in (("CV", cv(v, 1) if v.shape[1] > 1 else np.full(ND, np.nan)), ("share", 100 * z.mean(1))): d.update({f"{k}{n}_median": np.median(x), f"{k}{n}_low": np.percentile(x, 2.5), f"{k}{n}_high": np.percentile(x, 97.5)})
def run(MC, MO, ok, seed):
    rows, box, pool = [], {}, {k: [] for k in ("c", "cz", "o", "oz", "r", "rz", "p", "pz", "k", "kz")}
    for i in I:
        t = TF[i]; rng = np.random.default_rng(seed + i); c, o = MC[i] & ok[i], MO[i] & ok[i]; q = ok[i] & ~c & ~o; ref = o if o.any() else c; box[t] = [F[i, c], F[i, o]]; rows += [line(t, "ChIP-seq", F[i, c], T[i, c]), line(t, "ours", F[i, o], T[i, o])]
        if not ref.any(): box[t].append(F[i, o]); rows.append(line(t, "random", F[i, o], T[i, o])); continue
        g = matched(i, ref, q, rng); pl = plain(ref, q, rng); v, z = F[i][g], T[i][g]; d = line(t, "random", F[i][pl[0]], T[i][pl[0]]); rg_(d, "draws_", F[i][pl], T[i][pl]); rg_(d, "same_expression_as_ours_", v, z); box[t].append(F[i][pl[0]])
        if c.any(): k = matched(i, c, q, rng); rg_(d, "same_expression_as_ChIP_", F[i][k], T[i][k]); pool["k"].append(F[i][k]); pool["kz"].append(T[i][k])
        rows.append(d); pool["c"].append(F[i, c]); pool["cz"].append(T[i, c]); pool["o"].append(F[i, o]); pool["oz"].append(T[i, o])
        if o.any(): pool["r"].append(v); pool["rz"].append(z); pool["p"].append(F[i][pl]); pool["pz"].append(T[i][pl])
    A = {k: np.concatenate(v, 0 if k in ("c", "cz", "o", "oz") else 1) for k, v in pool.items()}; n = f"All {len(I)} TFs"; d = line(n, "random", A["p"][0], A["pz"][0]); rg_(d, "draws_", A["p"], A["pz"]); rg_(d, "same_expression_as_ours_", A["r"], A["rz"]); rg_(d, "same_expression_as_ChIP_", A["k"], A["kz"]); box[n] = [A["c"], A["o"], A["p"][0]]; return pd.DataFrame([line(n, "ChIP-seq", A["c"], A["cz"]), line(n, "ours", A["o"], A["oz"]), d] + rows), box
def fig(D, box, od, leg, f_):  # TFs along the x axis; CV of each box in three rows on top, the row names serve as the legend
    n = list(box)[-1]; T_ = [n] + od; x = np.r_[0, np.arange(len(od)) + 1.35]; f, a = plt.subplots(figsize=(13.6, 5.4)); tk = [2 ** -.5, 2 ** -.25, 1, 2 ** .25, 2 ** .5]; a.axhline(1, color="#777777", lw=.8, ls=(0, (3, 3)), zorder=0); C3 = D.set_index(["TF", "set"]).CV; tr = a.get_xaxis_transform(); Y_ = (1.185, 1.115, 1.045)
    q = D[["p5", "p95"]].values; assert q.min() >= .72 and q.max() <= 1.4; a.text(-.62, 1.262, "CV", transform=tr, ha="right", va="center", fontsize=11.5, fontweight="bold")
    for k, (dx, c, s_) in enumerate(((-.27, GN, "ChIP-seq"), (0, OR, "ours"), (.27, GR, "random"))):
        bx(a, [box[t][k] for t in T_], x + dx, .23, [c] * len(T_), True, .9); a.text(-.62, Y_[k], leg[k], transform=tr, ha="right", va="center", fontsize=11); a.add_patch(matplotlib.patches.Rectangle((-2.78, Y_[k] - .02), .26, .04, transform=tr, facecolor=c, edgecolor="black", lw=.5, clip_on=False))
        for t, u in zip(T_, x): a.text(u, Y_[k], f"{C3[t, s_]:.3f}", transform=tr, ha="center", va="center", fontsize=10.5, fontweight="bold" if t == n else "normal")
    a.set_yscale("log", base=2); a.set_ylim(2 ** -.5, 2 ** .5); logax(a.yaxis, .7, 1.42, tk); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}" if abs(v - 1) > .01 else "1")); a.set_xlim(-.55, x[-1] + .55); a.set_xticks(x, T_, fontsize=11, rotation=45, ha="right", rotation_mode="anchor"); a.get_xticklabels()[0].set_fontweight("bold"); a.tick_params(axis="x", length=0); a.tick_params(axis="y", labelsize=11); a.set_ylabel("Fold change after knockdown\n(knockdown / control)", fontsize=12); f.subplots_adjust(left=.135, right=.99, top=.77, bottom=.17); f.savefig(f"{PL}/{f_}.png", dpi=300); plt.close(f)
D1, B1_ = run(CM, LS["binding_bc"]["top 1,000"], OK, 20262000); x = D1[(D1.set == "ChIP-seq") & ~D1.TF.str.startswith("All")].sort_values("CV", ascending=False); od = list(x.TF)
fig(D1, B1_, od, ["ChIP-seq links", "Our links", "Random genes"], "fold_change_boxes_chip_ours_random_link_lists")
with pd.ExcelWriter(f"{OUTD}/fold_change_boxes_chip_ours_random.xlsx", engine="openpyxl") as w: D1.round(4).to_excel(w, sheet_name="link_lists", index=False)
for n, D in (("LINKS", D1),):
    print(f"@@{n}"); r = lambda v, k=2: "-" if not np.isfinite(v) else f"{v:.{k}f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.{k}f}"
    for t in dict.fromkeys(D.TF):
        g = D[D.TF == t].set_index("set"); print(t, "|", " | ".join(f"{k} {int(w.genes)}: " + " ".join(r(w[p], 3) for p in ("p5", "p25", "p50", "p75", "p95")) + f"; CV {r(w.CV, 3)} SD {r(w.SD_log2, 3)} z {r(w.share, 1)}" for k, w in g.iterrows())); w = g.loc["random"]
        if "draws_CV_median" in w and np.isfinite(w.draws_share_median): print("   ", "draws CV", r(w.draws_CV_median, 3), f"({r(w.draws_CV_low, 3)}-{r(w.draws_CV_high, 3)}) z {r(w.draws_share_median, 1)} ({r(w.draws_share_low, 1)}-{r(w.draws_share_high, 1)}); same expression CV {r(w.same_expression_as_ours_CV_median, 3)} ({r(w.same_expression_as_ours_CV_low, 3)}-{r(w.same_expression_as_ours_CV_high, 3)}) z {r(w.same_expression_as_ours_share_median, 1)} ({r(w.same_expression_as_ours_share_low, 1)}-{r(w.same_expression_as_ours_share_high, 1)}); matched to ChIP CV {r(w.same_expression_as_ChIP_CV_median, 3)} ({r(w.same_expression_as_ChIP_CV_low, 3)}-{r(w.same_expression_as_ChIP_CV_high, 3)}) z {r(w.same_expression_as_ChIP_share_median, 1)} ({r(w.same_expression_as_ChIP_share_low, 1)}-{r(w.same_expression_as_ChIP_share_high, 1)})")
print("done")
