# m78 amendment 1 (SPEC.md): tables a-f for the matched-control versions, from m78_eval.py. Report only; the benchmark stays top 25 %.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import rankdata
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m78_cell_selection_check"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True); NP = 10000
D = np.load(f"{O}/selections_controls.npz", allow_pickle=True); P = D["tfs"].astype(str); Q = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True); assert (Q["panel"].astype(str) == P).all(); INF = pd.read_csv(f"{O}/units_controls.tsv", sep="\t"); RDS = [f"rand25_{d}" for d in range(10)]
LAB = {"top25_lane": "Top 25%, all controls", "top25_cut": "Top 25%, same cut", "top25_guide": "Top 25%, guide matched", "top25_total": "Top 25%, total matched", "all_lane": "All cells, all controls", "all_guide": "All cells, guide matched", "all_total": "All cells, total matched"}; SEL = list(LAB); zs = lambda s: [D[f"z|{x}"].astype(float) for x in (RDS if s == "rand25" else [s])]
US = {s: set.intersection(*[set(np.flatnonzero(np.isfinite(z).any(1))) for z in zs(s)]) for s in SEL}; COM = np.array(sorted(set.intersection(*US.values()))); print({s: len(v) for s, v in US.items()}, "common", len(COM))
SETS = [(s, "common", COM) for s in SEL] + [(s, "all usable", np.array(sorted(US[s]))) for s in SEL]; L = Q["L"].astype(bool); RAW = Q["C"].astype(float)
def diag(M, I):
    q = M[np.ix_(I, I)]; m = len(I); d0 = np.trace(q) / m; tot = q.sum(); gap = lambda d: d - (tot - m * d) / (m * (m - 1)); rng = np.random.default_rng(20261214); pm = np.array([q[np.arange(m), rng.permutation(m)].mean() for _ in range(NP)]); rk = 1 + (q > np.diag(q)[:, None]).sum(1); return dict(own=d0, others=(tot - m * d0) / (m * (m - 1)), gap=gap(d0), p_own_larger=(1 + (pm >= d0 - 1e-12).sum()) / (NP + 1), p_two_sided=(1 + (np.abs(pm - pm.mean()) >= abs(d0 - pm.mean()) - 1e-12).sum()) / (NP + 1), own_first=int((rk == 1).sum()), own_top5=int((rk <= 5).sum()), median_rank=float(np.median(rk)))
A, BB, CC, EE = [], [], [], []
for s, sn, I in SETS:
    q = INF[INF.selection.isin(RDS if s == "rand25" else [s]) & INF.TF.isin(P[I])]; nc = q.groupby(["selection", "TF"]).cells.sum().groupby("TF").mean(); fo = np.exp(q.assign(l=np.log(q.own_gene_fold.clip(lower=1e-3))).groupby("TF").l.mean()); A.append(dict(selection=LAB[s], TFs_set=sn, TFs=len(I), cells_median=nc.median(), cells_min=nc.min(), cells_max=nc.max(), own_gene_fold_median=fo.median(), TFs_with_fold_below_0_5=int((fo < .5).sum())))
    ch = D[f"chance|{s}"][:, I]
    for c in (2, 3): v = np.mean([(np.abs(z[I]) >= c).sum(1) for z in zs(s)], 0); h = np.mean([(np.abs(x) >= c).sum(1) for x in ch], 0); BB.append(dict(selection=LAB[s], TFs_set=sn, TFs=len(I), cutoff=c, targets=v.sum(), median_per_TF=np.median(v), chance=h.sum(), real_over_chance=v.sum() / h.sum()))
    for mode in ("full", "equal") if sn == "common" else ("full",): CC.append(dict(selection=LAB[s], TFs_set=sn, cells=mode, TFs=len(I), **diag(D[f"half_{mode}|{s}"], I)))
    ms = []
    for z in zs(s):
        M = np.full((79, 79), np.nan)
        for i in I:
            for j in I: g = np.isfinite(z[i]) & np.isfinite(z[j]); M[i, j] = np.corrcoef(rankdata(RAW[i, g]), rankdata(z[j, g]))[0, 1]
        ms.append(M)
    M = np.mean(ms, 0); dg = M[I, I]; ot = np.array([np.mean(np.delete(M[i, I], a)) for a, i in enumerate(I)]); EE.append(dict(selection=LAB[s], TFs_set=sn, TFs=len(I), median_rho_own=np.median(dg), median_rho_others=np.median(ot), **diag(M, I)))
A, BB, CC, EE = map(pd.DataFrame, (A, BB, CC, EE))
# paired comparison of the gaps
pt = {(m, s): np.array([D[f"half_{m}|{s}"][i, i] - np.mean(np.delete(D[f"half_{m}|{s}"][i, COM], a)) for a, i in enumerate(COM)]) for m in ("full", "equal") for s in SEL}; PC = []
for m in ("full", "equal"):
    for a, b in [(v, "top25_lane") for v in SEL[1:]] + [("top25_guide", "all_lane"), ("top25_total", "all_lane"), ("all_total", "all_lane")]: d = pt[m, a] - pt[m, b]; bs = d[np.random.default_rng(20261214).integers(0, len(d), (NP, len(d)))].mean(1); PC.append(dict(cells=m, comparison=f"{LAB[a]} - {LAB[b]}", gap_difference=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), TFs_higher=int((d > 0).sum()), TFs=len(d)))
PC = pd.DataFrame(PC); win = {m: LAB[max(SEL, key=lambda s: pt[m, s].mean())] for m in ("full", "equal")}; print("largest gap:", win)
T = pd.DataFrame({"TF": P[COM]});
for s in SEL: q = INF[INF.selection == (s)].groupby("TF").cells.sum(); T[f"cells {LAB[s]}"] = T.TF.map(q).values
for m in ("full", "equal"):
    for s in SEL: H = D[f"half_{m}|{s}"]; T[f"own {LAB[s]} ({m})"] = H[COM, COM]; T[f"own - others {LAB[s]} ({m})"] = pt[m, s]
# d: Stage 1 links with the margin-kept swap (m69 B2)
def chain(Lm, ns=1000, burn=20000, thin=300):
    rng = np.random.default_rng(20261211); k = len(Lm); S = [np.flatnonzero(x) for x in Lm]
    def trade():
        a, b = rng.choice(k, 2, replace=False); x, y = S[a], S[b]; ao = np.setdiff1d(x, y, assume_unique=True); bo = np.setdiff1d(y, x, assume_unique=True)
        if not len(ao) or not len(bo): return
        ab = np.intersect1d(x, y, assume_unique=True); pool = np.concatenate([ao, bo]); rng.shuffle(pool); S[a] = np.sort(np.concatenate([ab, pool[:len(ao)]])); S[b] = np.sort(np.concatenate([ab, pool[len(ao):]]))
    for _ in range(burn): trade()
    for _ in range(ns):
        for _ in range(thin): trade()
        M = np.zeros_like(Lm)
        for j in range(k): M[j, S[j]] = True
        yield M
DD = []; jobs = {}
for s, sn, I in SETS: jobs.setdefault(tuple(I), []).append((s, sn))
for I, what in jobs.items():
    I = np.array(I); okg = np.isfinite(zs("top25_lane" if set(I) <= US["top25_lane"] else "all_lane")[0][I]); Lm = L[I] & okg; TT = {w: [(np.abs(np.nan_to_num(z[I])) >= 2) & okg for z in zs(w[0])] for w in what}; nul = {w: [] for w in what}
    for M in chain(Lm):
        for w in what: nul[w].append(np.mean([(M & t).sum() for t in TT[w]]))
    for w in what: h = np.mean([(Lm & t).sum() for t in TT[w]]); n = np.mean([t.sum() for t in TT[w]]); u = np.array(nul[w]); DD.append(dict(selection=LAB[w[0]], TFs_set=w[1], TFs=len(I), links=int(Lm.sum()), targets=n, in_both=h, precision=100 * h / Lm.sum(), recall=100 * h / n, base_rate=100 * n / okg.sum(), swap_mean=u.mean(), observed_over_swap=h / u.mean(), p=(1 + (u >= h).sum()) / (1 + len(u))))
DD = pd.DataFrame(DD)
with pd.ExcelWriter(f"{O}/cell_selection_controls.xlsx") as w:
    for n, d in (("a_cells", A), ("b_targets", BB), ("c_split_halves", CC), ("c_gap_differences", PC), ("d_stage1_links", DD), ("e_simple_binding", EE), ("f_per_TF", T)): d.to_excel(w, sheet_name=n, index=False)
    pd.DataFrame({"note": ["Benchmark unchanged (top 25 %). Definitions in SPEC.md.", "full = all cells of the selection; equal = each unit thinned to its top-25 % cell count.", "Controls: all = all control cells of the lane; same cut = top 25 % of them by sgRNA UMI; matched = lane x 20 strata of sgRNA or total UMI.", f"Largest own - others gap: full {win['full']}, equal {win['equal']}."]}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 330); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 60)
for n, d in (("a", A), ("b", BB), ("c", CC), ("c diff", PC), ("d", DD), ("e", EE), ("f", T)): print("\n##", n); print(d.round(4).to_string(index=False))
print("done")
