# m84 (SPEC.md, "Added: the one combination, and ChIP-seq agreement of the imputed peaks called over ATAC"). usage: links | chip | book
import sys; CB_W = sys.argv[1]; CB_B = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; CB_D = f"{CB_B}/out/regulome_stage1"; CB_N = "parameter_sweep_one_change_at_a_time_dec20"
if CB_W != "book":
    sys.argv = ["x", "build", "imp" if CB_W == "links" else "raw", "atac"]; b_ = open(f"{CB_B}/m84_imputed_why.py").read(); exec(b_[:b_.index("    setup(); MK = {m: marks(f)")])
if CB_W == "links":
    setup(); MK = {m: marks(f) for m, f in FM.items()}; gt = np.flatnonzero(OKG); EXP = np.array([np.median(np.nan_to_num(np.r_[HIC[gt, HW - k], HIC[gt, HW + k]])) for k in range(23)], float)
    with Pool(min(NC, 16)) as p: RS = p.map(one, [(t, "impq", "6a") for t in TFS], chunksize=1)
    L = np.zeros((2, len(TFS), nG), bool)
    for t, _, _, o, _ in RS:
        if o is not None: L[0, TFS.index(t)], L[1, TFS.index(t)] = o["all"], o["2"]
    assert (L[0] == np.load(f"{WY_O}/lists_imp_atac.npz")["impq|6a"]).all(); np.savez_compressed(f"{CB_D}/{CB_N}_lists_combination.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **{"impq|6a over ATAC and only beyond the neighbouring bin": L[1]}); print("row 6a equals the saved lists")
elif CB_W == "chip":
    setup()
    n18 = [t for t in CT if t != "ZNF768"]; CI = {t: merged(*(lambda E: (E["c"], E["s"], E["e"]))(sites(t, "chip")[0])) for t in n18}
    for v in ("6a", "6b"):
        H = np.full((18, 18), np.nan)
        for x, t in enumerate(n18):
            D = pd.read_csv(f"{WY_O}/sites_over_ATAC_{v}/{t}.summits.tsv.gz", sep="\t"); D = D[D.q >= WY_Q].drop_duplicates("bin")
            if len(D) >= 50: m = D.summit.values // 1000 * 1000; H[x] = [100 * touch(D.c.values.astype(str), m, m + 1000, CI[u]).mean() for u in n18]
        dg = np.diag(H).copy(); np.fill_diagonal(H, np.nan); om = np.nanmean(H, 0); f_ = dg / om; print("@@CHIP", v, "median fold", round(float(np.nanmedian(f_)), 2), "above 1.2 in", int((f_ > 1.2).sum()), "of", int(np.isfinite(f_).sum())); [print(f"{t}|{a_:.1f}|{c_:.1f}|{d_:.2f}") for t, a_, c_, d_ in zip(n18, dg, om, f_)]
else:
    sys.path.append("/work/users/d/y/dyy12/envs/pptx_pydeps"); import numpy as np, pandas as pd, openpyxl; W = f"{CB_B}/out/imputed_why"; SL = {}; s_ = open(f"{CB_B}/m84_parameter_sweep.py").read(); exec(s_[s_.index("SW_L = {"):s_.index("SW_P4 = {")]); SN = {"chip": "ChIP-seq", "own": "our data", "impq": "imputed unmasked"}
    A = pd.concat([pd.read_csv(f"{W}/swapped_{x}.tsv", sep="\t") for x in ("sweep", "atac", "combination")]); A["source"] = A.source.map(SN); A["setting"] = [SW_L.get(r, {"6a": "peaks called over ATAC, total scaling", "6b": "peaks called over ATAC, scaled in ATAC peaks"}.get(r, "peaks called over ATAC (total scaling) and only beyond the neighbouring bin")) for r in A.row]; A = A[["source", "TFs", "setting", "TFs_with_list", "median_genes", "genes", "precision_pct", "recall_pct", "over_same_expression", "low", "high", "own_over_swapped", "swap_p"]].rename(columns=dict(genes="pairs", over_same_expression="ratio_to_random")); A.to_csv(f"{CB_D}/{CB_N}_right_or_wrong_TF.tsv", sep="\t", index=False)
    C = pd.read_csv(f"{W}/counts_imp_atac.tsv", sep="\t"); C = C[["TF", "row", "peaks", "peaks_linking", "genes", "tested"]].rename(columns=dict(peaks="peaks_input", peaks_linking="peaks_with_a_link", genes="genes_linked", tested="tested_genes")); Z = np.load(f"{CB_D}/{CB_N}_lists_combination.npz"); k = [x for x in Z.files if "|" in x][0]; N = dict(zip(Z["tfs"].astype(str), Z[k].sum(1))); C["genes_linked_only_beyond_neighbouring_bin"] = [N[t] if r == "6a" else np.nan for t, r in zip(C["TF"], C["row"])]; C.to_csv(f"{CB_D}/{CB_N}_imputed_over_ATAC.tsv", sep="\t", index=False)
    f = f"{CB_D}/{CB_N}.xlsx"; w = openpyxl.load_workbook(f)
    for n, d in (("right or wrong TF", A.round(4)), ("per TF, imputed over ATAC", C)):
        assert n not in w.sheetnames; q = w.create_sheet(n); q.append(list(d.columns)); [q.append([None if isinstance(v, float) and np.isnan(v) else v.item() if hasattr(v, "item") else v for v in r]) for r in d.itertuples(index=False)]; q.freeze_panes = "A2"; [setattr(q.column_dimensions[y[0].column_letter], "width", 48 if y[0].value == "setting" else 19) for y in q.columns]
    q = w["notes"]; q.append(["Sheet right or wrong TF: own_over_swapped compares the hits of the same lists in the knockdown of the TF with the hits in the knockdowns of other TFs; 1 means no better than a wrong TF. swap_p is its p value."]); q.append(["Over ATAC: imputed peaks called with the HEK293T ATAC reads as the MACS2 background; 6a scaled by all reads, 6b by the reads in ATAC peaks."]); w.save(f); print(w.sheetnames); print("@@SWAP"); print(A.round(3).to_csv(sep="|", index=False))
print("done")
