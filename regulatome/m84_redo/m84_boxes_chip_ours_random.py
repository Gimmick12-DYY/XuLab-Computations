# m84 (SPEC.md, "Boxes: ChIP-seq, ours, random"): fold change of the ChIP-seq genes, our genes and random genes of the same expression side by side, 19 TFs; top 1,000 link lists and top 200 promoter-peak genes.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); exec(s[:s.index("def test(")]); import os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm; import glob; [fm.fontManager.addfont(p) for p in glob.glob("/work/users/d/y/dyy12/fonts/arial/*.ttf")]; plt.rcParams.update({"font.family": "Arial", "axes.spines.top": False, "axes.spines.right": False})
b_ = open(f"{R}/m84_redo/m84_fold_change_boxes.py").read(); exec("\n".join(l for l in b_.split("\n") if l.startswith(("def bx(", "def logax("))))
_p = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True); assert (_p["tfs"].astype(str) == np.array(TF)).all(); F = 2.0 ** _p["lfc"].astype(float); P = np.load(f"{R}/m84_redo/out/fold_change_distribution/own_promoter_sets_mane_start.npz", allow_pickle=True); assert (P["tfs"].astype(str) == np.array(TF)).all()
U_ = pd.read_excel(f"{R}/m84_redo/out/gene_start/gene_start_vs_mane.xlsx", sheet_name="genes").drop_duplicates("name", keep="last").set_index("name").reindex(M8["genes"].astype(str)); NM1 = ~np.isfinite(U_.main.values.astype(float)); OKm = OK & ~NM1
def top(A, n): M = np.zeros_like(OK); [M[i].__setitem__((lambda k: k[np.argsort(-A[i, k], kind="stable")[:n]])(np.flatnonzero((A[i] > 0) & OKm[i])), True) for i in range(len(TF))]; return M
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
        g = matched(i, ref, q, rng); pl = plain(ref, q, rng); v, z = F[i][g], T[i][g]; d = line(t, "random", v[0], z[0]); d["matched_to"] = "ours" if o.any() else "ChIP-seq"; rg_(d, "draws_", v, z); rg_(d, "plain_", F[i][pl], T[i][pl]); box[t].append(v[0])
        if c.any(): k = matched(i, c, q, rng); rg_(d, "matched_to_ChIP_", F[i][k], T[i][k]); pool["k"].append(F[i][k]); pool["kz"].append(T[i][k])
        rows.append(d); pool["c"].append(F[i, c]); pool["cz"].append(T[i, c]); pool["o"].append(F[i, o]); pool["oz"].append(T[i, o])
        if o.any(): pool["r"].append(v); pool["rz"].append(z); pool["p"].append(F[i][pl]); pool["pz"].append(T[i][pl])
    A = {k: np.concatenate(v, 0 if k in ("c", "cz", "o", "oz") else 1) for k, v in pool.items()}; n = f"All {len(I)} TFs"; d = line(n, "random", A["r"][0], A["rz"][0]); d["matched_to"] = "ours"; rg_(d, "draws_", A["r"], A["rz"]); rg_(d, "plain_", A["p"], A["pz"]); rg_(d, "matched_to_ChIP_", A["k"], A["kz"]); box[n] = [A["c"], A["o"], A["r"][0]]; return pd.DataFrame([line(n, "ChIP-seq", A["c"], A["cz"]), line(n, "ours", A["o"], A["oz"]), d] + rows), box
def fig(D, box, od, leg, f_):
    n = list(box)[-1]; y = np.r_[0, np.arange(len(od)) + 1.35]; f, a = plt.subplots(figsize=(5.4, 10.6)); tk = [.5, .71, 1, 1.41, 2]; a.axvline(1, color="#777777", lw=.8, ls=(0, (3, 3)), zorder=0)
    for k, (dy, c) in enumerate(((-.27, GN), (0, OR), (.27, GR))):
        V_ = [box[t][k] for t in [n] + od]; m = [j for j, v in enumerate(V_) if len(v) >= 10]; bx(a, [V_[j] for j in m], y[m] + dy, .23, [c] * len(m), False, .9); [a.plot(v, np.full(len(v), y[j] + dy), "o", ms=3, color=c, mew=0) for j, v in enumerate(V_) if 0 < len(v) < 10]
    q = D[["p5", "p95"]].values[D.genes >= 10]; print(f_, "5 % points from", np.nanmin(q), "95 % points to", np.nanmax(q)); lo, hi = (.5, 2) if np.nanmin(q) >= .5 and np.nanmax(q) <= 2 else (.35, 2.83); tk = tk if lo == .5 else [.35, .5, .71, 1, 1.41, 2, 2.83]
    a.set_xscale("log", base=2); a.set_xlim(lo, hi); logax(a.xaxis, lo, hi, tk); a.set_yticks(y, [n] + od, fontsize=11); a.get_yticklabels()[0].set_fontweight("bold"); a.set_ylim(y[-1] + .6, -.6); a.tick_params(axis="y", length=0); a.tick_params(axis="x", labelsize=11); a.set_xlabel("Fold change after knockdown (knockdown / control)", fontsize=12); f.legend([matplotlib.patches.Patch(facecolor=c, edgecolor="black", lw=.5) for c in (GN, OR, GR)], leg, frameon=False, ncol=3, loc="upper center", fontsize=11, columnspacing=1.2, handlelength=1.4); f.subplots_adjust(left=.17, right=.96, top=.955, bottom=.06); f.savefig(f"{PL}/{f_}.png", dpi=300); plt.close(f)
PO, PC_ = np.where(OKm, P["own_reads"], 0), np.where(OKm, P["chip"], 0); assert [int((top(PC_, 200))[i].sum() > 0) for i in I].count(0) == 2
D1, B1_ = run(CM, LS["binding_bc"]["top 1,000"], OK, 20262000); D2, B2_ = run(top(PC_, 200), top(PO, 200), OKm, 20263000); x = D1[(D1.set == "ChIP-seq") & ~D1.TF.str.startswith("All")].sort_values("CV", ascending=False); od = list(x.TF)
fig(D1, B1_, od, ["ChIP-seq links", "Our links", "Random genes"], "fold_change_boxes_chip_ours_random_link_lists"); fig(D2, B2_, od, ["ChIP-seq peaks", "Our peaks", "Random genes"], "fold_change_boxes_chip_ours_random_promoter_peaks")
with pd.ExcelWriter(f"{OUTD}/fold_change_boxes_chip_ours_random.xlsx", engine="openpyxl") as w: D1.round(4).to_excel(w, sheet_name="link_lists", index=False); D2.round(4).to_excel(w, sheet_name="promoter_peaks", index=False)
for n, D in (("LINKS", D1), ("PEAKS", D2)):
    print(f"@@{n}"); r = lambda v, k=2: "-" if not np.isfinite(v) else f"{v:.{k}f}".replace("0.", ".", 1) if abs(v) < 1 else f"{v:.{k}f}"
    for t in dict.fromkeys(D.TF):
        g = D[D.TF == t].set_index("set"); print(t, "|", " | ".join(f"{k} {int(w.genes)}: " + " ".join(r(w[p], 3) for p in ("p5", "p25", "p50", "p75", "p95")) + f"; CV {r(w.CV, 3)} SD {r(w.SD_log2, 3)} z {r(w.share, 1)}" for k, w in g.iterrows())); w = g.loc["random"]
        if "draws_CV_median" in w and np.isfinite(w.draws_share_median): print("   ", "draws CV", r(w.draws_CV_median, 3), f"({r(w.draws_CV_low, 3)}-{r(w.draws_CV_high, 3)}) z {r(w.draws_share_median, 1)} ({r(w.draws_share_low, 1)}-{r(w.draws_share_high, 1)}); plain CV {r(w.plain_CV_median, 3)} ({r(w.plain_CV_low, 3)}-{r(w.plain_CV_high, 3)}) z {r(w.plain_share_median, 1)} ({r(w.plain_share_low, 1)}-{r(w.plain_share_high, 1)}); matched to ChIP CV {r(w.matched_to_ChIP_CV_median, 3)} ({r(w.matched_to_ChIP_CV_low, 3)}-{r(w.matched_to_ChIP_CV_high, 3)}) z {r(w.matched_to_ChIP_share_median, 1)} ({r(w.matched_to_ChIP_share_low, 1)}-{r(w.matched_to_ChIP_share_high, 1)})")
print("done")
