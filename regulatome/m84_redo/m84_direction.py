# m84 (SPEC.md, "Direction of the change after knockdown of repressors"): do the linked genes of repressors go up, against the other genes of the same knockdown.
s9_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_boxes.py").read(); import sys; sys.argv = ["x"]; exec(s9_[:s9_.index("LV, LC = lists(K_)")]); b0_ = open(f"{R}/m84_redo/m84_expression_matched.py").read(); e_ = b0_.index("for i in range(len(TF)): e = "); exec(b0_[b0_.index("BIN = np.full"):b0_.index("\n", e_)])
L2 = np.log2(F); K2 = np.load(f"{OUTD}/control_fold_changes.npz", allow_pickle=True)["lfc"].astype(float); ZS = np.where(OK, np.nan_to_num(M8["Z"]), 0); N_ = np.load(f"{OUTD}/control_draws.npz", allow_pickle=True); assert (N_["tfs"].astype(str) == np.array(TF)).all(); own = 100 * (1 - N_["own_kd"].astype(float) / N_["own_control"].astype(float))
an = pd.read_csv(f"{R}/m6_improve/signed_v1/tf_sign_annotation.tsv", sep="\t").set_index("tf"); CL = np.array([an.predicted_sign.get(t, "unknown") if an.confidence.get(t, "low") in ("high", "medium") else "unknown" for t in TF]); zr = np.load(f"{OI}/strength_ranks.npz"); A = lists("C")
LS_ = {}
for n, k in (("ChIP-seq", "chip"), ("Raw Binding-BC", "raw"), ("Imputed, unmasked", "unmasked")):
    for c in (1000, 2000): LS_[n, f"top {c:,}"] = (zr[k] > 0) & (zr[k] <= c) & OK
    LS_[n, "all links"] = A[n]
rng = np.random.default_rng(20272900); G = [dict(TF=TF[i], cls=CL[i], cells=int(NCELL[i]), own_gene_knockdown_pct=own[i], all_genes_median_fc=2 ** np.median(L2[i, OK[i]]), control_cells_median_fc=2 ** np.median([np.median(K2[d, i, OK[i]]) for d in range(20)]), control_low=2 ** min(np.median(K2[d, i, OK[i]]) for d in range(20)), control_high=2 ** max(np.median(K2[d, i, OK[i]]) for d in range(20)), z2p5_up=int((ZS[i] >= 2.5).sum()), z2p5_down=int((ZS[i] <= -2.5).sum())) for i in range(len(TF))]; G = pd.DataFrame(G); P = []
for (n, c), M in LS_.items():
    for i in range(len(TF)):
        l = M[i]; m = int(l.sum())
        if m < 50: continue
        x = L2[i]; nb = np.bincount(BIN[i][l], minlength=20); dr = np.concatenate([x[rng.choice(np.flatnonzero(BIN[i] == b), (1000, k))] for b, k in enumerate(nb) if k], 1); r = np.median(dr, 1); o = np.median(x[l]); kc = [np.median(K2[d, i, l]) for d in range(20)]; u, w = int((ZS[i][l] >= 2.5).sum()), int((ZS[i][l] <= -2.5).sum())
        P.append(dict(binding=n, genes_in_list=c, TF=TF[i], cls=CL[i], genes=m, linked_median_fc=2 ** o, all_genes_median_fc=2 ** np.median(x[OK[i]]), matched_median_fc=2 ** np.median(r), matched_low=2 ** np.percentile(r, 2.5), matched_high=2 ** np.percentile(r, 97.5), control_cells_median_fc=2 ** np.median(kc), control_low=2 ** min(kc), control_high=2 ** max(kc), shift_log2=o - np.median(r), call="up" if o > np.percentile(r, 97.5) else "down" if o < np.percentile(r, 2.5) else "same", up=u, down=w, all_up=int((ZS[i] >= 2.5).sum()), all_down=int((ZS[i] <= -2.5).sum())))
P = pd.DataFrame(P); Q = []
for (n, c, k), q in P.groupby(["binding", "genes_in_list", "cls"], sort=False):
    v = q.shift_log2.values; b = v[rng.integers(0, len(v), (10000, len(v)))].mean(1); e = (q.up + q.down) * q.all_up / (q.all_up + q.all_down).clip(lower=1); Q.append(dict(binding=n, genes_in_list=c, cls=k, TFs=len(q), median_of_linked_medians=q.linked_median_fc.median(), median_of_all_gene_medians=q.all_genes_median_fc.median(), below_1=int((q.linked_median_fc < 1).sum()), shift_pct=100 * (2 ** v.mean() - 1), shift_low=100 * (2 ** np.percentile(b, 2.5) - 1), shift_high=100 * (2 ** np.percentile(b, 97.5) - 1), TFs_up=int((q.call == "up").sum()), TFs_down=int((q.call == "down").sum()), TFs_same=int((q.call == "same").sum()), hits_up=int(q.up.sum()), hits_down=int(q.down.sum()), up_pct=100 * q.up.sum() / max(1, (q.up + q.down).sum()), up_pct_expected_from_all_genes=100 * e.sum() / max(1, (q.up + q.down).sum())))
Q = pd.DataFrame(Q); B = []
for b in range(5):
    m = [(BIN[i] // 4 == b) & OK[i] for i in range(len(TF))]; B.append(dict(fifth_of_control_expression=b + 1, knockdown_median_fc=np.median([2 ** np.median(L2[i, m[i]]) for i in range(len(TF))]), control_cells_median_fc=np.median([2 ** np.median(K2[d, i, m[i]]) for i in range(len(TF)) for d in range(20)]), knockdown_mean_fc=np.median([F[i, m[i]].mean() for i in range(len(TF))]), control_cells_mean_fc=np.median([(2 ** K2[d, i, m[i]]).mean() for i in range(len(TF)) for d in range(20)])))
B = pd.DataFrame(B); g = G.groupby("cls").agg(TFs=("TF", "size"), all_genes_median_fc=("all_genes_median_fc", "median"), below_1=("all_genes_median_fc", lambda v: int((v < 1).sum())), up=("z2p5_up", "sum"), down=("z2p5_down", "sum"), own=("own_gene_knockdown_pct", "median")).reset_index(); g["up_pct"] = 100 * g.up / (g.up + g.down)
for n, d in (("CLASS_ALL_GENES", g), ("POOLED", Q), ("EXPRESSION", B), ("TF", G), ("PER_TF", P)): print("@@" + n); print(d.round(4).to_csv(sep="|", index=False))
OD = f"{R}/m84_redo/out/direction"; os.makedirs(OD, exist_ok=True)
with pd.ExcelWriter(f"{OD}/direction_after_knockdown_by_TF_class.xlsx", engine="openpyxl") as w:
    for n, d in (("classes_linked_genes", Q), ("classes_all_genes", g), ("per_TF_linked_genes", P), ("per_TF_all_genes", G), ("by_expression", B)): d.round(4).to_excel(w, sheet_name=n, index=False)
print("done")
