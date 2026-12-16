# m84 (SPEC.md, "The 10 usable TFs, one by one"): hits of each Stage 1 list and of the ChIP-seq links in the 10 TFs with 50 or more FDR 10 % targets, against random genes of the same expression and plain random genes.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_expression_matched.py").read(); s = s[:s.index("OUT = pd.DataFrame(")]; a_ = "return dict(TFs_with_list=k,"; assert s.count(a_) == 1; exec(s.replace(a_, "return dict(q_same=np.percentile(sm, (50, 2.5, 97.5)), q_plain=np.percentile(pl, (50, 2.5, 97.5)), TFs_with_list=k,"))
TEN = ["E4F1", "NRF1", "NME2", "DNMT1", "CTCF", "ZNF746", "ZNF143", "FOXK1", "SETDB1", "RBPJ"]; FD = OK & (np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True)["q_pooled"] <= .1); MS = [("ChIP-seq ABC", CM)] + [(MOD[m][3], LS[m]["top 1,000"]) for m in MOD]; u_ = lambda l: np.isin(TF, l); rows = []; QQ = {"q_same": [], "q_plain": []}; NL = []
CHT = [t for t in TEN if t in CH]; GR = [(t, [t]) for t in TEN] + [("All 10", TEN), ("All 10 without NRF1", [t for t in TEN if t != "NRF1"]), ("5 with ChIP-seq", CHT)]
for xn, X in (("z2.5", T), ("FDR10", FD)):
    for k, (g, l) in enumerate(GR):
        for j, (m, M) in enumerate(MS):
            if m == "ChIP-seq ABC" and g.startswith("All"): continue
            u = u_(l)
            if not (M & u[:, None]).any(): continue
            r = test(u, M, X, 20262300 + 10 * k + j); NL.append(r["TFs_with_list"]); [QQ[q].append(r[q]) for q in QQ]; rows.append(dict(targets=xn, TFs=g, model=m, list_genes=r["genes"], targets_total=int(X[u].sum()), hits=r["hits"], hit_pct=100 * r["hits"] / r["genes"], same_expression=r["same_expression"], over_same=r["over_same"], low=r["same_low"], high=r["same_high"], p=r["same_p"], plain=r["plain"], over_plain=r["over_plain"], plain_p=r["plain_p"], own_over_swapped=r["own_over_swapped_same_expression"], swap_p=r["swap_same_p"]))
D = pd.DataFrame(rows)
for n, k in (("q_same", "same_expression"), ("q_plain", "plain")): v = np.array(QQ[n]); D[[f"{k}_median", f"{k}_low", f"{k}_high"]] = v
cells = pd.Series(np.load(f"{R}/m84_redo/out/fold_change_distribution/control_fold_changes.npz", allow_pickle=True)["cells"], index=TF); D.insert(2, "cells", [int(cells[dict(GR)[g]].sum()) for g in D.TFs]); D["precision_pct"] = D.hit_pct; D["recall_pct"] = 100 * D.hits / D.targets_total; D["lists_for_TFs"] = NL; D = D.drop(columns=["hit_pct"])
print("@@TEN"); print(D.round(3).to_csv(sep="|", index=False)); D.to_csv(f"{R}/m84_redo/out/own_top1000/ten_tfs.tsv", sep="\t", index=False)
with pd.ExcelWriter(f"{O}/stage1_10_confident_TFs.xlsx", engine="openpyxl") as w: [D[D.targets == x].replace([np.inf, -np.inf], np.nan).round(4).to_excel(w, sheet_name=n, index=False) for x, n in (("FDR10", "FDR_10pct_targets"), ("z2.5", "z_2p5_targets"))]
z = lambda v: f"{v:g}"; n_ = {"ChIP-seq ABC": "ChIP", "Old ABC": "old", "Binding-BC": "ours"}
for x in ("FDR10", "z2.5"):
    print("@@LINES", x)
    for g, _ in GR:
        q = D[(D.targets == x) & (D.TFs == g) & D.model.isin(n_)]; print(f"{g} | {q.cells.iloc[0]} cells | {q.targets_total.iloc[0]} targets | " + " | ".join(f"{n_[w.model]} {w.list_genes}: {w.hits} ({w.precision_pct:.1f} %, recall {w.recall_pct:.1f} %); plain {z(w.plain_median)} ({z(w.plain_low)}-{z(w.plain_high)}) {w.over_plain:.2f}x; same expr {z(w.same_expression_median)} ({z(w.same_expression_low)}-{z(w.same_expression_high)}) {w.over_same:.2f}x" for w in q.itertuples()))
print("done")
