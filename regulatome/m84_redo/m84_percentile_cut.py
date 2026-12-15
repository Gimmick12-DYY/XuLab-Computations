# m84: keep the top X % of each TF's own linked genes in place of a fixed top 1,000, three ABC models (SPEC.md, "Percentile cut by model"). Ranks of m84_list_rules.py, uncapped lists. Descriptive, the rule stays top 1,000.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; F = f"{R}/m84_redo/out/three_models/per_tf_precision_recall_three_models.xlsx"; M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); T = M8["tfs"].astype(str); OK = M8["OK"]; T2 = OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2)
K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True); assert (K["tfs"].astype(str) == T).all() and (K["genes"].astype(str) == M8["genes"].astype(str)).all()
MOD = {"Old ABC": "Current ABC", "Binding-BC": "Own binding", "Denoised ATAC-BC": "Denoised ATAC", "Binding-BC, by reads x contact": "Own binding, reads x contact"}; s69 = ((K["Current ABC"] > 0) & OK).any(1); assert s69.sum() == 69; SK = np.zeros(len(T), bool); SK[np.argsort(-T2.sum(1), kind="stable")[:26]] = True; ALL = np.ones(len(T), bool); CUT = [100, 75, 50, 25, 10, 5]; out = []; G = {}
for m, k in MOD.items():
    r = np.where(OK, K[k], 0); n0 = (r > 0).sum(1)
    for x in CUT:
        q = np.zeros_like(r); o = np.argsort(np.where(r > 0, r, 10 ** 9), axis=1, kind="stable"); np.put_along_axis(q, o, np.arange(1, r.shape[1] + 1)[None], 1); L0 = (r > 0) & (q <= np.ceil(n0 * x / 100)[:, None]); G[m, x] = L0.sum(1)
        for g, u in (("same 69 TFs", s69), ("26 TFs, most targets", SK)) + ((("all 77 TFs", ALL),) if m.startswith("Binding") else ()):
            ix = np.flatnonzero(u); L = L0[ix]; t = T2[ix]; n = L.sum(1); W = n > 0; h = int((L & t).sum()); e = (n * t.sum(1) / OK[ix].sum(1)).sum(); H = L[W].astype(np.float32) @ t[W].T.astype(np.float32); rng = np.random.default_rng(20261214); c = W.sum(); p = np.array([H[rng.permutation(c), np.arange(c)].sum() for _ in range(10000)])
            out.append(dict(TFs=g, model=m, kept_pct=x, TFs_with_links=int(c), pairs=int(n.sum()), median_genes=float(np.median(n[W])), min_genes=int(n[W].min()), max_genes=int(n.max()), TFs_under_100_genes=int((n[W] < 100).sum()), precision_pct=100 * h / n.sum(), recall_pct=100 * h / t.sum(), random_recall_pct=100 * e / t.sum(), real_over_random=h / e, real_over_swapped=h / p.mean(), swap_p=(1 + (p >= h).sum()) / 10001))
D = pd.DataFrame(out); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200); print(D.round(3).to_string(index=False)); q = D[D.TFs == "same 69 TFs"]
W = pd.DataFrame([dict({"Kept per TF": f"top {x} %"}, **{f"{m}: {n}": q[(q.model == m) & (q.kept_pct == x)][k].iloc[0] for m in MOD for n, k in (("precision %", "precision_pct"), ("recall %", "recall_pct"), ("real / random", "real_over_random"), ("median genes", "median_genes"))}) for x in CUT]); P = pd.DataFrame({"TF": T, **{f"{m}, top {x} %": v for (m, x), v in G.items()}})
with pd.ExcelWriter(F, engine="openpyxl", mode="a", if_sheet_exists="replace") as w: W.round(3).to_excel(w, sheet_name="percentile_cut_by_model", index=False); D.round(4).to_excel(w, sheet_name="percentile_cut_details", index=False); P.to_excel(w, sheet_name="percentile_cut_genes_per_TF", index=False)
print("done")
