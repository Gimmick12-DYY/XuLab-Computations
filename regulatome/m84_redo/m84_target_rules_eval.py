# m84 (SPEC.md, "Stricter target rules"), step 2: the benchmark under each rule, then the three models against it.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out"; F = f"{O}/three_models/per_tf_precision_recall_three_models.xlsx"; M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TF = M8["tfs"].astype(str); OK = M8["OK"]; D = np.load(f"{O}/target_rules/target_rules.npz", allow_pickle=True); RU = list(D["rules"].astype(str)); assert (D["tfs"].astype(str) == TF).all(); T2 = D["T"][0]; assert (T2 == (OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2))).all()
K = np.load(f"{O}/list_rules/ranks.npz", allow_pickle=True); s69 = ((K["Current ABC"] > 0) & OK).any(1); SK = np.zeros(len(TF), bool); SK[np.argsort(-T2.sum(1), kind="stable")[:26]] = True; C = D["control"]; LFC = D["lfc"]; B, M = [], []
print("median control CP10k, all tested genes", np.median(C[OK]).round(3)); base_ = np.median(C[OK])
for q, r in enumerate(RU):
    T = D["T"][q]; n = T.sum(1); ch = D["chance"][q].mean(0); rp = (T & (D["repeats"][q] >= 10)).sum(1); top = r.startswith("top")
    B.append(dict(rule=r, targets=int(n.sum()), median=float(np.median(n)), least=int(n.min()), most=int(n.max()), TFs_50plus=int((n >= 50).sum()), TFs_20plus=int((n >= 20).sum()), TFs_none=int((n == 0).sum()), chance=np.nan if top else ch.sum(), real_over_chance=np.nan if top else n.sum() / max(ch.sum(), .1), TFs_2x_chance=np.nan if top else int((n >= 2 * np.maximum(ch, .5)).sum()), repeat_in_halves=int(rp.sum()), repeat_pct=100 * rp.sum() / max(n.sum(), 1), repeat_pct_without_top5=100 * np.delete(rp, np.argsort(-n)[:5]).sum() / max(np.delete(n, np.argsort(-n)[:5]).sum(), 1), control_CP10k_median=np.median(C[T]), under_0_1_CP10k_pct=100 * (C[T] < .1).mean(), up_pct=100 * (LFC[T] > 0).mean()))
    for m, k in (("Old ABC", "Current ABC"), ("Binding-BC", "Own binding"), ("Denoised ATAC-BC", "Denoised ATAC")):
        rk = np.where(OK, K[k], 0); o = np.argsort(np.where(rk > 0, rk, 10 ** 9), axis=1, kind="stable"); x = np.zeros_like(rk); np.put_along_axis(x, o, np.arange(1, rk.shape[1] + 1)[None], 1); n0 = (rk > 0).sum(1)
        for cut, L0 in (("top 1,000", (rk > 0) & (rk <= 1000)), ("top 10 %", (rk > 0) & (x <= np.ceil(n0 * .1)[:, None]))):
            for g, u in (("69 TFs", s69), ("26 TFs, most targets", SK)):
                L, t, ok = L0[u], T[u], OK[u]; c = L.sum(1); W = c > 0; h = int((L & t).sum()); e = (c * t.sum(1) / ok.sum(1)).sum(); Hh = L[W].astype(np.float32) @ t[W].T.astype(np.float32); rng = np.random.default_rng(20261214); a = int(W.sum()); p = np.array([Hh[rng.permutation(a), np.arange(a)].sum() for _ in range(10000)]); M.append(dict(rule=r, list=cut, TFs=g, model=m, hits=h, precision_pct=100 * h / c.sum(), random_precision_pct=100 * e / c.sum(), recall_pct=100 * h / max(t.sum(), 1), real_over_random=h / max(e, 1e-9), real_over_swapped=h / max(p.mean(), 1e-9), swap_p=(1 + (p >= h).sum()) / 10001))
B, M = pd.DataFrame(B), pd.DataFrame(M); print("@@BENCH"); print(B.round(2).to_csv(sep="|", index=False)); print("@@MODELS rule|prec/recall real:random swap(p) for old, binding, denoised")
for (c, g), q in M.groupby(["list", "TFs"], sort=False):
    print("##", c, g)
    for r, v in q.groupby("rule", sort=False): print(r, *[f"{w.hits} hits, {w.precision_pct:.2f}/{w.recall_pct:.2f}, {w.real_over_random:.2f}, {w.real_over_swapped:.2f} ({w.swap_p:.3f})" for w in v.itertuples()], sep=" | ")
P = pd.DataFrame({"TF": TF, **{r: D["T"][q].sum(1) for q, r in enumerate(RU)}})
with pd.ExcelWriter(F, engine="openpyxl", mode="a", if_sheet_exists="replace") as w: B.round(3).to_excel(w, sheet_name="target_rule_sweep", index=False); M.round(4).to_excel(w, sheet_name="target_rule_models", index=False); P.to_excel(w, sheet_name="target_rule_per_TF", index=False)
print("done")
