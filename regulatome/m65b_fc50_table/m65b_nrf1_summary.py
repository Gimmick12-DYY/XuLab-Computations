# m65b: NRF1 before / after as a 2D count summary (linked set and the plotted matched draw 0), from the same inputs and draw as m65b.py.
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True)
TFS = list(F["tfs"].astype(str)); UG = F["genes"].astype(str); OK = F["OK"]; L = (F["FA"][:, :, 0] > 0) & OK; LFC = F["LFC"]
FU = np.load(f"{R}/m50_stage1_log2fc/out/unit_mean_cp10k.npz", allow_pickle=True); u_ = FU["units"].astype(str); g_ = pd.Series(np.arange(len(FU["genes"])), index=FU["genes"].astype(str)); g_ = g_[~g_.index.duplicated(keep="last")]; cc = g_.reindex(UG).values; mc = ~np.isnan(cc); ci = cc[mc].astype(int)
i = TFS.index("NRF1"); ks = [k for k, u in enumerate(u_) if u.split("|")[0] == "NRF1"]
NC = np.full(len(UG), np.nan); KD = np.full(len(UG), np.nan); NC[mc] = np.mean([FU["ntc_cp10k"][k][ci] for k in ks], 0); KD[mc] = np.mean([FU["kd_cp10k"][k][ci] for k in ks], 0)
ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(L[i]); nl = np.setdiff1d(ok, lk); rng = np.random.default_rng(20261207 + i)
dec = pd.qcut(pd.Series(NC[ok]).rank(method="first"), 10, labels=False).values; dg = np.full(len(UG), -1); dg[ok] = dec
need = pd.Series(dg[lk]).value_counts(); pools = {d: nl[dg[nl] == d] for d in need.index}
g0 = np.concatenate([rng.choice(pools[d], size=min(c, len(pools[d])), replace=False) for d, c in need.items()])
FCB = [(np.log2(1.5), np.inf, "up >= 1.5x"), (np.log2(1.1), np.log2(1.5), "up 1.1-1.5x"), (-np.log2(1.1), np.log2(1.1), "within 1.1x"), (-np.log2(1.5), -np.log2(1.1), "down 1.1-1.5x"), (-1, -np.log2(1.5), "down 1.5-2x"), (-np.inf, -1, "down >= 2x")]
for nm, g in (("ABC-linked", lk), ("random, same expression (draw 0)", g0)):
    l = LFC[i, g]; d = dg[g] + 1; T = pd.DataFrame({b: [int(((d == k) & (l >= lo) & (l < hi) if hi != np.inf else (d == k) & (l >= lo)).sum()) for k in range(1, 11)] for lo, hi, b in FCB}, index=[f"decile {k}" for k in range(1, 11)])
    T.loc["total"] = T.sum(); print(f"NRF1, {nm}, n = {len(g)}"); print(T.to_string()); print()
