# m81 amendment 6 (SPEC.md): tests for inside ATAC, low-accessibility, both, and the moved reference; sheets added to tf_abc_comparison.xlsx; bar figure.
import sys; sys.argv = ["x", "allcells"]; s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_eval.py").read(); exec(s0[:s0.index('if __name__ == "__main__":')]); DN = True
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W = np.load(f"{O}/split_scores.npz", allow_pickle=True); NM = {"inside": "Inside ATAC", "low": "Low-accessibility", "full": "Both"}; SC = {NM[k]: W[k][ix] for k in NM}; RA = W["rand"][ix]; RN = [f"Moved {r}" for r in range(RA.shape[1])]; SC |= {n: RA[:, r].astype(float) for r, n in enumerate(RN)}
LI = {f"{n}, top N": top(SC[n]) for n in SC}; LI |= {f"{a}, share 0.02 of {b}": W[f"L_{k}"][ix] & OK for k, a, b in (("in_full", "Inside ATAC", "all"), ("low_full", "Low-accessibility", "all"), ("in_within", "Inside ATAC", "its part"), ("low_within", "Low-accessibility", "its part"))}; LI["Both, share 0.02 of all"] = (W["L_in_full"] | W["L_low_full"])[ix] & OK
GRN = [ALL, "with Stage 1 links", "dev", "test", "broad", "without links"]; MAIN = list(NM.values())
if __name__ == "__main__":
    KY = [(v, y) for v in SC for y in ("|z|", "signed z") if v in MAIN or y == "|z|"]; LN = [l for l in LI if not l.startswith("Moved")]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: MM = dict(zip(KY, p.map(matrix, KY, chunksize=1))); T1 = pd.DataFrame([r for x in p.imap(swaps, LN, chunksize=1) for r in x])
    T1 = T1[T1.TFs.isin(GRN)]; rng = np.random.default_rng(20261214); T2, TR = [], []
    for (v, y), M in MM.items():
        ow = np.diag(M); ot = np.array([np.nanmean(np.delete(M[i], i)) for i in range(NT)])
        for gn in GRN:
            g = np.flatnonzero(GR[gn] & np.isfinite(ow)); j = rng.integers(0, NT - 1, (NP, len(g))); j += j >= g; u = np.nanmedian(M[g, j], 1); m = np.median(ow[g]); T2.append(dict(score=v, z=y, TFs=gn, n_TFs=len(g), median_rho_own=m, median_rho_others=u.mean(), lo=np.percentile(u, 2.5), hi=np.percentile(u, 97.5), own_minus_others=m - u.mean(), p_two_sided=(1 + (np.abs(u - u.mean()) >= abs(m - u.mean())).sum()) / (NP + 1)) | {f"diag_{k}": x for k, x in diag(M, g).items() if k != "n_TFs"})
    T2 = pd.DataFrame(T2)
    for gn in GRN:
        g = GR[gn]
        for c in (2, 3):
            pr = [100 * (LI[f"{n}, top N"] & T[c])[g].sum() / LI[f"{n}, top N"][g].sum() for n in RN]; rc = [100 * (LI[f"{n}, top N"] & T[c])[g].sum() / T[c][g].sum() for n in RN]; r = dict(TFs=gn, cutoff=c, moved_list_size=np.mean([LI[f"{n}, top N"][g].sum() for n in RN]), moved_precision=np.mean(pr), moved_lo=min(pr), moved_hi=max(pr), moved_recall=np.mean(rc))
            for n in MAIN: L_ = LI[f"{n}, top N"][g]; r |= {f"{n} list": int(L_.sum()), f"{n} precision": 100 * (L_ & T[c][g]).sum() / L_.sum(), f"{n} recall": 100 * (L_ & T[c][g]).sum() / T[c][g].sum()}
            r["draws_below_low"] = int((np.array(pr) < r["Low-accessibility precision"]).sum()); TR.append(r)
    TR = pd.DataFrame(TR); B_ = MM["Both", "|z|"]; I_ = MM["Inside ATAC", "|z|"]; GA_ = pd.DataFrame([dict(TFs=gn, n=int(GR[gn].sum()), median_gain_rho=np.nanmedian((np.diag(B_) - np.diag(I_))[GR[gn]]), TFs_higher=int((np.diag(B_) > np.diag(I_))[GR[gn]].sum()), gain_in_hits=int((LI["Both, top N"] & T[2])[GR[gn]].sum() - (LI["Inside ATAC, top N"] & T[2])[GR[gn]].sum())) for gn in GRN])
    CT = pd.read_csv(f"{O}/split_counts.tsv", sep="\t"); CT["group"] = np.where(CT.TF.isin(TFS[BROAD]), "broad", np.where(CT.TF.isin(TFS[n1 == 0]), "without links", "other")); x = CT.set_index("TF").reindex(TFS); pr = lambda M: 100 * (M & T[2]).sum(1) / np.maximum(M.sum(1), 1)
    PT = pd.DataFrame(dict(TF=TFS, set=SET, group=x.group.values, reads_outside_ATAC_pct=x.reads_outside_ATAC_pct.values, score_share_low_pct=x.score_share_low_pct.values, genes_only_low=x.genes_only_low.values, list_size=NN, base_rate=100 * T[2].sum(1) / OK.sum(1), **{f"precision {n}": pr(LI[f"{n}, top N"]) for n in MAIN}, precision_moved=np.mean([pr(LI[f"{n}, top N"]) for n in RN], 0), **{f"rho |z| {n}": np.diag(MM[n, "|z|"]) for n in MAIN}))
    with pd.ExcelWriter(f"{O}/tf_abc_comparison.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w:
        CT.to_excel(w, sheet_name="atac_split_counts", index=False); r = 0
        for d in (T1, T2, TR, GA_): d.to_excel(w, sheet_name="atac_split_tests", index=False, startrow=r); r += len(d) + 3
        PT.to_excel(w, sheet_name="atac_split_per_tf", index=False)
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 400); pd.set_option("display.max_columns", 60); print(CT.sum(numeric_only=True).round(0).to_string()); print(CT.groupby("group").median(numeric_only=True).T.round(2).to_string()); print(CT.median(numeric_only=True).round(2).to_string())
    for d in (T1, T2[~T2.score.str.startswith("Moved")], T2[T2.score.str.startswith("Moved")].groupby("TFs")[["median_rho_own", "median_rho_others", "own_minus_others"]].agg(["mean", "min", "max"]).reset_index(), TR.T, GA_, PT): print(); print(d.round(4).to_string(index=d is TR.T))
    print(TR.T.round(3).to_string()); plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); co = ["#9A9A9A", "#7FA6DB", "#D98C1F"]; gs = [(ALL, "All TFs"), ("dev", "Development"), ("test", "Held out"), ("broad", "Broad"), ("without links", "No peak links")]; q = T1[T1.cutoff == 2].set_index(["list", "TFs"])
    for mode, (w_, h_, fs) in {"slide": (10, 4.8, 16), "paper": (4.6, 2.2, 7)}.items():
        f, a = plt.subplots(figsize=(w_, h_)); z = fs / 16
        for k, n in enumerate(MAIN): a.bar(np.arange(len(gs)) + (k - 1) * .27, [q.loc[(f"{n}, top N", g)].precision / q.loc[(f"{n}, top N", g)].base_rate for g, _ in gs], .25, color=co[k], label=n)
        a.axhline(1, color="#444444", ls="--", lw=1 * z); a.set_xticks(range(len(gs)), [x for _, x in gs]); a.set_ylabel("Precision / base rate", fontsize=fs); a.tick_params(labelsize=fs * .9, width=.8 * z, length=4 * z); a.legend(frameon=False, fontsize=fs * .9, ncol=3, loc="lower center", bbox_to_anchor=(.5, 1)); f.tight_layout(); [f.savefig(f"{O}/../plots/tf_abc_atac_split_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
    print("done")
