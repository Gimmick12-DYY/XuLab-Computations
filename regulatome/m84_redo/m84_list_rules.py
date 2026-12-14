# m84 amendment 2 (SPEC.md): precision and recall for shorter gene lists. Report only.
import sys; sys.argv = ["x", "allcells"]; s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_eval.py").read(); exec(s0[:s0.index("def matrix(a):")])
OUT = f"{R}/m84_redo/out/list_rules"; PL = f"{R}/m84_redo/plots/list_rules"; os.makedirs(OUT, exist_ok=True); os.makedirs(PL, exist_ok=True); HALF = NG // 2; T2 = T[2]; LDN = np.load(f"{O}/tf_abc_dn.npz", allow_pickle=True); BN = str(np.load(f"{O}/eval_dn.npz", allow_pickle=True)["best"]); print("denoised version", BN)
FO, FC = [np.load(f"{R}/m84_redo/out/{k}/features.npz", allow_pickle=True) for k in ("own", "current")]; assert (FO["tfs"].astype(str) == TFS).all() and (FO["OK"] == OK).all(); nm = list(FO["abc_names"].astype(str)); col = lambda F_, n: F_["FA"][:, :, nm.index(n)].astype(float)
L = {"Current ABC": L1 & OK, "Own binding": (FO["FA"][:, :, 0] > 0) & OK, "Denoised ATAC": (LDN[f"{BN}|LS"][ix][:, 1, 0] | LDN["W10"][ix]) & OK}; SO = {th: np.zeros((NT, NG)) for th in (.02, .05, .1, .2)}; SD = np.zeros((NT, NG))
for i, t in enumerate(TFS):
    z = np.load(f"{O}/links/{t}.E-peak.A-own.npz")
    for th in SO: k = (z["reads"] >= 5) & (z["share"] >= th); SO[th][i] = np.bincount(z["gene"][k], z["share"][k], NG)
    z = np.load(f"{O}/links_dn/{t}.{BN.replace(' ', '.')}.npz"); SD[i] = np.bincount(z["gene"], z["share"], NG)
assert (((SO[.02] > 0) & OK) == L["Own binding"]).all() and np.allclose(np.where(OK, SO[.02], 0), col(FO, "abc_sum"), atol=1e-3) and not ((SD > 0) & OK & ~L["Denoised ATAC"]).any()
sg = col(FC, "signal_max"); SCO = {"Current ABC": (col(FC, "abc_sum"), sg), "Own binding": (SO[.02], col(FO, "signal_max")), "Denoised ATAC": (SD, sg), "Own binding, reads x contact": (D["E-peak A-own|S"][ix], col(FO, "signal_max"))}; L["Own binding, reads x contact"] = L["Own binding"]
RK = {}  # rank of each gene in its TF's list, 0 = not on the list
for s, (a, b) in SCO.items():
    r = np.zeros((NT, NG), int); rng = np.random.default_rng(20261214)
    for i in range(NT): g = np.flatnonzero(L[s][i]); o = g[np.lexsort((rng.random(len(g)), -b[i, g], -np.round(a[i, g], 6)))]; r[i, o] = np.arange(1, len(g) + 1)
    RK[s] = r; print(s, "genes with a zero score on the lists", int((L[s] & (a <= 0)).sum()), "of", int(L[s].sum()))
NS_ = (250, 500, 1000, 2000); LI = {f"{s} | whole list": M for s, M in L.items() if "reads x" not in s}
for s in SCO:
    for N in NS_: LI[f"{s} | top {N:,}"] = (RK[s] > 0) & (RK[s] <= N)
for th in (.05, .1, .2): LI[f"Own binding | share >= {th:.2f}"] = (SO[th] > 0) & OK
LI["Own binding | cut to half of all genes"] = (RK["Own binding"] > 0) & (RK["Own binding"] <= HALF)
base = 100 * T2.sum(1) / OK.sum(1); GR = {ALL: np.ones(NT, bool), "dev": SET == "development", "test": SET == "heldout", "broad": BROAD, "other": ~BROAD}
def ptf(M): k, h = M.sum(1), (M & T2).sum(1); return k, np.where(k > 0, 100 * h / np.maximum(k, 1), np.nan), np.where(k > 0, 100 * h / T2.sum(1), np.nan)
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: SW = pd.DataFrame([r for x in p.imap(swaps, list(LI), chunksize=1) for r in x])
    S2 = SW[SW.cutoff == 2].set_index(["list", "TFs"]); rows = []
    for n, M in LI.items():
        k, p_, r_ = ptf(M); s, rule = n.split(" | "); a = S2.loc[(n, ALL)]; N = int(rule[4:].replace(",", "")) if rule.startswith("top") else 0; u = M.any(1)
        rows.append(dict(setting=s, rule=rule, TFs=int(u.sum()), genes_median=np.median(k[u]), genes_max=k.max(), TFs_over_half=int((k > HALF).sum()), TFs_shorter_than_N=int((k[u] < N).sum()) if N else 0, links=int(M.sum()), precision=a.precision, recall=a.recall, base_of_links=(k * base).sum() / k.sum(), median_precision=np.nanmedian(p_), median_recall=np.nanmedian(r_), obs_over_swap=a.observed_over_swap, p=a.p, precision_dev=S2.loc[(n, "dev")].precision, ratio_dev=S2.loc[(n, "dev")].observed_over_swap, p_dev=S2.loc[(n, "dev")].p, precision_heldout=S2.loc[(n, "test")].precision, ratio_heldout=S2.loc[(n, "test")].observed_over_swap, p_heldout=S2.loc[(n, "test")].p, TFs_above_base=int((p_ > base).sum()), max_recall=np.nanmax(r_)))
    A = pd.DataFrame(rows); B = []; lo = np.array([1, 101, 251, 501, 1001, 2001, 5001]); hi = np.r_[lo[1:] - 1, NG]; bo = base / 100
    for s in SCO:
        for gn in (ALL, "broad", "other"):
            for a, b in zip(lo, hi):
                M = (RK[s] >= a) & (RK[s] <= b) & GR[gn][:, None]; k = M.sum(1); u = np.flatnonzero(k); n = k.sum()
                if not n: continue
                h = (M & T2).sum(); oth = np.array([np.mean([(M[i] & T2[j]).sum() / max((M[i] & OK[j]).sum(), 1) / bo[j] for j in range(NT) if j != i]) for i in u]); B.append(dict(setting=s, TFs=gn, ranks=f"{a:,}-{b:,}" if b < NG else "over 5,000", n_TFs=len(u), genes=int(n), precision=100 * h / n, base=(k * base).sum() / n, over_base=h / (k * bo).sum(), same_genes_other_knockdowns_over_base=(k[u] * bo[u] * oth).sum() / (k * bo).sum()))
    B = pd.DataFrame(B); P = pd.DataFrame(dict(TF=TFS, set=SET, broad=BROAD, targets=T2.sum(1), base=base))
    for n, M in LI.items(): P[f"{n} | genes"], P[f"{n} | precision"], P[f"{n} | recall"] = ptf(M)
    with pd.ExcelWriter(f"{OUT}/gene_list_rules.xlsx") as w:
        for n, d in (("rules", A), ("precision_by_rank", B), ("per_TF", P), ("swap_tests", SW)): d.to_excel(w, sheet_name=n, index=False)
        pd.DataFrame({"note": ["Definitions in m84_redo/SPEC.md, amendment 2. All-cell knockdowns, |z| >= 2, 77 TFs.", "base_of_links = base rate of the TFs, weighted by their number of links. obs_over_swap = targets found / targets found after swapping the lists between TFs.", "TFs_shorter_than_N: TFs whose whole list is shorter than N."]}).to_excel(w, sheet_name="notes", index=False)
    np.savez_compressed(f"{OUT}/ranks.npz", tfs=TFS, genes=D["genes"], **RK)
    pd.set_option("display.width", 400); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 300); print("@@A"); print(A.round(3).to_csv(sep="\t", index=False)); print("@@B"); print(B.round(3).to_csv(sep="\t", index=False))
    three = ["Current ABC", "Own binding", "Denoised ATAC"]; q = P[["TF", "broad", "targets", "base"] + [f"{s} | top 1,000 | {m}" for s in three for m in ("genes", "precision", "recall")]].sort_values(["Current ABC | top 1,000 | precision", "Own binding | top 1,000 | precision"], ascending=False, na_position="last", kind="stable").reset_index(drop=True); print("@@P"); print(q.round(2).to_csv(sep="\t", index=False)); print("@@R"); print(P[P.TF.isin(["RBBP4", "XPA", "NFYA", "NRF1"])].T.to_string())
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); CO = dict(zip(three, ("#9A9A9A", "#D98C1F", "#3B6FB6"))); save = lambda f, n, m: ([f.savefig(f"{PL}/{n}_{m}.{e}", dpi=200 if m == "slide" else 600) for e in ("png", "pdf", "svg")], plt.close(f)); q = q[q[[f"{s} | top 1,000 | genes" for s in three]].sum(1) > 0]; y = np.arange(len(q))
    for mode, (w, h, fs, ft) in {"slide": (20, 9.5, 18, 12), "paper": (7.2, 3.8, 7, 4.8)}.items():
        f, ax = plt.subplots(2, 1, figsize=(w, h), sharex=True); z = fs / 18
        for x, m, t in zip(ax, ("precision", "recall"), ("Precision (%)", "Recall (%)")):
            for k, s in enumerate(three): x.bar(y + (k - 1) * .27, q[f"{s} | top 1,000 | {m}"].fillna(0), .27, color=CO[s], lw=0, label=s)
            x.set_ylabel(t, fontsize=fs); x.tick_params(axis="y", labelsize=fs * .85, width=.8 * z, length=4 * z); x.tick_params(axis="x", length=0); x.set_xlim(-.7, len(q) - .3); [v.set_linewidth(.8 * z) for v in x.spines.values()]
        ax[0].legend(frameon=False, fontsize=fs * .9, loc="upper right"); ax[1].set_xticks(y, q.TF, rotation=90, fontsize=ft); f.tight_layout(); save(f, "per_tf_top1000", mode)
    for mode, (w, h, fs) in {"slide": (13, 5.6, 17), "paper": (5.4, 2.4, 6.5)}.items():
        f, ax = plt.subplots(1, 2, figsize=(w, h), sharey=True); z = fs / 17
        for x, gn, t in zip(ax, ("other", "broad"), ("Other TFs (67)", "Broad TFs (10)")):
            for k, s in enumerate(three): d = B[(B.setting == s) & (B.TFs == gn)].set_index("ranks").reindex(B.ranks.unique()); x.bar(np.arange(len(d)) + (k - 1) * .27, d.precision.fillna(0), .27, color=CO[s], lw=0, label=s)
            x.set_xticks(np.arange(len(d)), d.index, rotation=40, ha="right", fontsize=fs * .8); x.set_title(t, fontsize=fs); x.set_xlabel("Rank in the TF's gene list", fontsize=fs); x.tick_params(axis="y", labelsize=fs * .85, width=.8 * z, length=4 * z); x.tick_params(axis="x", length=0); [v.set_linewidth(.8 * z) for v in x.spines.values()]
        ax[0].set_ylabel("Precision (%)", fontsize=fs); ax[1].legend(frameon=False, fontsize=fs * .85, loc="upper right"); f.tight_layout(); save(f, "precision_by_rank", mode)
    print("done")
