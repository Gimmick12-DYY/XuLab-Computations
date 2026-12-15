# m84: how the gene cap per TF changes the overlap with Perturb-seq, for the three ABC models. Ranks of m84_list_rules.py; targets all-cell |z| >= 2. Descriptive, the rule stays top 1,000.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; F = f"{R}/m84_redo/out/three_models/per_tf_precision_recall_three_models.xlsx"; M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); T = M8["tfs"].astype(str); OK = M8["OK"]; T2 = OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2)
K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); assert (K["tfs"].astype(str) == T).all() and (K["genes"].astype(str) == M8["genes"].astype(str)).all()
MOD = {"Old ABC": "Current ABC", "Binding-BC": "Own binding", "Denoised ATAC-BC": "Denoised ATAC"}; CAP = [250, 500, 1000, 2000, 3000, 5000, None]; s69 = ((K["Current ABC"] > 0) & OK).any(1); assert s69.sum() == 69; ALL = np.ones(len(T), bool); out = []
for g, u, ms in (("same 69 TFs", s69, list(MOD)), ("all 77 TFs", ALL, ["Binding-BC"])):
    ix = np.flatnonzero(u); t = T2[ix]; base = t.sum(1) / OK[ix].sum(1)
    for m in ms:
        r = K[MOD[m]][ix]
        for c in CAP:
            L = (r > 0) & (r <= (c or 10 ** 9)) & OK[ix]; n = L.sum(1); h = (L & t).sum(1); e = (n * base).sum(); H = L.astype(np.float32) @ t.T.astype(np.float32); rng = np.random.default_rng(20261214); p = np.array([H[rng.permutation(len(ix)), np.arange(len(ix))].sum() for _ in range(10000)])
            out.append(dict(TFs=g, model=m, cap=c or "no cap", linked_pairs=int(n.sum()), median_genes_per_TF=float(np.median(n)), TFs_shorter_than_cap=int((n < c).sum()) if c else "", hits=int(h.sum()), precision_pct=100 * h.sum() / n.sum(), random_precision_pct=100 * e / n.sum(), recall_pct=100 * h.sum() / t.sum(), random_recall_pct=100 * e / t.sum(), real_over_random=h.sum() / e, real_over_swapped=h.sum() / p.mean(), swap_p=(1 + (p >= h.sum()).sum()) / 10001))
D = pd.DataFrame(out); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); print(D.round(4).to_string(index=False)); q = D[D.TFs == "same 69 TFs"]
W = pd.DataFrame([dict({"Genes kept per TF": c or "no cap"}, **{f"{m}: {n}": q[(q.model == m) & (q.cap == (c or "no cap"))][k].iloc[0] for n, k in (("precision %", "precision_pct"), ("recall %", "recall_pct"), ("real / random", "real_over_random")) for m in MOD}) for c in CAP])
with pd.ExcelWriter(F, engine="openpyxl", mode="a", if_sheet_exists="replace") as w: W.round(3).to_excel(w, sheet_name="list_cap_by_model", index=False); D.round(4).to_excel(w, sheet_name="list_cap_details", index=False)
print("done")
