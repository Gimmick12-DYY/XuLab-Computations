# m84 amendment 3 (SPEC.md), steps 1 and 2: Stage 1 report and sweep on the top-1,000 lists.
import sys; PLOT = "plot" in sys.argv; sys.argv = ["x", "allcells"]; s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_eval.py").read(); exec(s0[:s0.index("def matrix(a):")])
W = f"{R}/m84_redo/out/own_top1000/stage1"; PL = f"{R}/m84_redo/plots/own_top1000/stage1"; os.makedirs(W, exist_ok=True); os.makedirs(PL, exist_ok=True); fo, fc = [np.load(f"{R}/m84_redo/out/{k}_top1000/features.npz", allow_pickle=True) for k in ("own", "current")]; assert (fo["tfs"].astype(str) == TFS).all(); FO = np.load(f"{R}/m84_redo/out/own/features.npz", allow_pickle=True); sg = FO["FA"][:, :, list(FO["abc_names"].astype(str)).index("signal_max")].astype(float); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True)
def top(th, rd, N=1000):
    M = np.zeros((NT, NG), bool); rng = np.random.default_rng(20261214)
    for i, t in enumerate(TFS): z = np.load(f"{O}/links/{t}.E-peak.A-own.npz"); k = (z["share"] >= th) & (z["reads"] >= rd); a = np.bincount(z["gene"][k], z["share"][k], NG); g = np.flatnonzero((a > 0) & OK[i]); M[i, g[np.lexsort((rng.random(len(g)), -sg[i, g], -np.round(a[g], 6)))][:N]] = True
    return M
A, B = [(f["FA"][:, :, 0] > 0) & OK for f in (fo, fc)]; assert (top(.02, 5) == A).all(), "the sweep code does not give back the final lists"
LI = {"Own binding, top 1,000": A, "Current ABC, top 1,000": B} | {f"Own binding, top {N:,}": (K["Own binding"] > 0) & (K["Own binding"] <= N) for N in (250, 500, 2000)} | {f"Own binding, share {th:.2f}, top 1,000": top(th, 5) for th in (.05, .1, .2)} | {f"Own binding, reads {r}, top 1,000": top(.02, r) for r in (2, 10)}
if __name__ == "__main__":
    if PLOT: S = pd.read_excel(f"{W}/stage1_top1000.xlsx", sheet_name="pooled_and_sweep")
    else:
        with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: S = pd.DataFrame([r for x in p.imap(swaps, list(LI), chunksize=1) for r in x])
    P_ = pd.DataFrame(dict(TF=TFS, set=SET, broad=BROAD, targets=T[2].sum(1), base=100 * T[2].sum(1) / OK.sum(1)))
    for n in list(LI)[:2]:
        M = LI[n]; k, h = M.sum(1), (M & T[2]).sum(1); P_[f"{n} | genes"], P_[f"{n} | found"] = k, h; P_[f"{n} | precision"] = np.where(k > 0, 100 * h / np.maximum(k, 1), np.nan); P_[f"{n} | recall"] = np.where(k > 0, 100 * h / T[2].sum(1), np.nan)
    M = [LI[n] for n in list(LI)[:2]]; print("genes shared by own and current lists", int((M[0] & M[1]).sum()), "of", int(M[0].sum()), int(M[1].sum())); pr = P_["Own binding, top 1,000 | precision"]; u = pr.notna(); print("own: TFs above base", int((pr > P_.base).sum()), "below", int((pr < P_.base).sum()), "of", int(u.sum()), "median P", round(pr.median(), 2), "median R", round(P_["Own binding, top 1,000 | recall"].median(), 2))
    with pd.ExcelWriter(f"{W}/stage1_top1000.xlsx") as w: S.to_excel(w, sheet_name="pooled_and_sweep", index=False); P_.to_excel(w, sheet_name="per_TF", index=False)
    c = ["list", "TFs", "n_TFs", "cutoff", "genes_median", "links", "targets", "in_both", "precision", "recall", "base_rate", "observed_over_swap", "p"]; print("@@S"); print(S[S.TFs.isin([ALL, "dev", "test", "broad"])][c].round(3).to_csv(sep="\t", index=False)); print("@@P"); print(P_.round(2).to_csv(sep="\t", index=False))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); CO = {"Own binding, top 1,000": "#D98C1F", "Current ABC, top 1,000": "#9A9A9A"}; save = lambda f, n, m: ([f.savefig(f"{PL}/{n}_{m}.{e}", dpi=200 if m == "slide" else 600) for e in ("png", "pdf", "svg")], plt.close(f)); q = P_[P_["Own binding, top 1,000 | genes"] > 0].sort_values("Own binding, top 1,000 | precision", ascending=False, kind="stable").reset_index(drop=True); y = np.arange(len(q))
    def deco(x, fs, z): x.tick_params(axis="y", labelsize=fs * .85, width=.8 * z, length=4 * z); x.tick_params(axis="x", length=0); [v.set_linewidth(.8 * z) for v in x.spines.values()]
    for mode, (w, h, fs, ft) in {"slide": (20, 11, 18, 12), "paper": (7.2, 4.4, 7, 4.8)}.items():
        f, ax = plt.subplots(3, 1, figsize=(w, h), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, .6])); z = fs / 18
        for x, m, t in zip(ax, ("precision", "recall", "genes"), ("Precision (%)", "Recall (%)", "Linked genes")):
            for k, n in enumerate(CO): x.bar(y + (k - .5) * .4, q[f"{n} | {m}"].fillna(0), .4, color=CO[n], lw=0, label=n.split(",")[0])
            x.set_ylabel(t, fontsize=fs); deco(x, fs, z); x.set_xlim(-.7, len(q) - .3)
        ax[0].legend(frameon=False, fontsize=fs * .9, loc="upper right"); ax[2].set_xticks(y, q.TF, rotation=90, fontsize=ft); f.align_ylabels(ax); f.tight_layout(); save(f, "per_tf_precision_recall_size", mode)
    s2 = S[(S.TFs == ALL) & (S.cutoff == 2)].set_index("list"); V = [("Genes per TF", [("250", "Own binding, top 250"), ("500", "Own binding, top 500"), ("1,000", "Own binding, top 1,000"), ("2,000", "Own binding, top 2,000")]), ("Smallest ABC share", [("0.02", "Own binding, top 1,000")] + [(f"{t:.2f}", f"Own binding, share {t:.2f}, top 1,000") for t in (.05, .1, .2)]), ("Fewest own reads", [("2", "Own binding, reads 2, top 1,000"), ("5", "Own binding, top 1,000"), ("10", "Own binding, reads 10, top 1,000")])]
    for mode, (w, h, fs) in {"slide": (13, 7, 17), "paper": (4.8, 2.8, 6.5)}.items():
        f, ax = plt.subplots(2, 3, figsize=(w, h), sharey="row", sharex="col", gridspec_kw=dict(width_ratios=[4, 4, 3])); z = fs / 17
        for c_, (t, v) in enumerate(V):
            for r_, m in enumerate(("precision", "recall")): x = ax[r_, c_]; x.bar(range(len(v)), [s2.loc[n, m] for _, n in v], .62, color=["#D98C1F" if n == "Own binding, top 1,000" else "#E9C48E" for _, n in v], lw=0); deco(x, fs, z)
            ax[1, c_].set_xticks(range(len(v)), [a for a, _ in v], fontsize=fs * .9); ax[1, c_].set_xlabel(t, fontsize=fs)
        ax[0, 0].set_ylabel("Precision (%)", fontsize=fs); ax[1, 0].set_ylabel("Recall (%)", fontsize=fs); f.tight_layout(); f.subplots_adjust(left=.1); f.align_ylabels(ax[:, 0]); save(f, "sweep", mode)
    print("done")
