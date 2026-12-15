# m85 (SPEC.md) step 3: A1 lists against reproducible targets; A2 Stage 1 numbers in thirds of knockdown strength; A3 per-TF table and rank correlations of the gap.
import sys, os
R = "/work/users/d/y/dyy12/XuLab/regulatome"; _s = open(f"{R}/m81_tf_abc/m81_build.py").read(); exec(_s[:_s.index('if __name__ == "__main__":')])  # ends, cnt, V, FR, CHS, Pool
from scipy.stats import spearmanr
O = f"{R}/m85_weak_signal/out"; SEED = 20261214
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS = list(M8["tfs"].astype(str)); OK = M8["OK"]; Z = np.nan_to_num(M8["Z"]); T2 = OK & (np.abs(Z) >= 2); NT = len(TFS)
LS = {k: (np.load(f"{R}/m84_redo/out/{k}_top1000/features.npz", allow_pickle=True)["FA"][:, :, 0] > 0) & OK for k in ("own", "current")}
H = np.load(f"{O}/halves.npz", allow_pickle=True); hp = list(H["tfs"].astype(str)); hi = [hp.index(t) for t in TFS]; REP = OK & (H["rep"][hi] >= 10); OPP = OK & (H["opp"][hi] >= 10)
def per_tf(L, T, lab):
    rows = []
    for i, t in enumerate(TFS):
        M = L[i]; n = int(M.sum())
        if not n: continue
        h = int((M & T[i]).sum()); nl = np.flatnonzero(OK[i] & ~M); rng = np.random.default_rng(SEED + i); m = min(n, len(nl)); s = np.array([100 * T[i, rng.choice(nl, m, replace=False)].mean() for _ in range(1000)]); a = 100 * h / n
        rows.append(dict(list=lab, TF=t, genes=n, targets=int(T[i].sum()), base=100 * T[i].sum() / OK[i].sum(), in_both=h, precision=a, recall=100 * h / T[i].sum() if T[i].sum() else np.nan, random=np.median(s), gap=a - np.median(s), p=(1 + (s >= a).sum()) / 1001))
    return pd.DataFrame(rows)
def swap(L, T, sel, NP=10000):
    ix = np.flatnonzero(sel & L.any(1)); Hm = np.array([[(L[a] & T[b]).sum() for b in ix] for a in ix], float); real = np.trace(Hm); rng = np.random.default_rng(SEED); nul = np.array([Hm[np.arange(len(ix)), rng.permutation(len(ix))].sum() for _ in range(NP)]); return real / nul.mean(), (1 + (nul >= real).sum()) / (NP + 1)
def pooled(q, L, T, sel, lab, gr):
    r, p = swap(L, T, sel); return dict(list=lab, group=gr, TFs=len(q), genes=q.genes.sum(), in_both=q.in_both.sum(), targets=q.targets.sum(), precision=100 * q.in_both.sum() / q.genes.sum(), recall=100 * q.in_both.sum() / max(q.targets.sum(), 1), base=100 * T[sel].sum() / OK[sel].sum(), median_gap=q.gap.median(), higher=int((q.gap > 0).sum()), lower=int((q.gap < 0).sum()), real_over_swapped=r, p_swap=p)
# A1
A1, P1 = [], []
for tn, T in (("all-cell |z| >= 2", T2), ("reproducible (>= 10 of 20 splits)", REP)):
    for k, L in LS.items(): q = per_tf(L, T, f"{k} | {tn}"); A1.append(q); P1.append(pooled(q, L, T, np.ones(NT, bool), f"{k} | {tn}", "all"))
A1 = pd.concat(A1, ignore_index=True); P1 = pd.DataFrame(P1); RC = pd.DataFrame(dict(TF=TFS, targets_z2=T2.sum(1), reproducible=REP.sum(1), opposite_sign_noise=OPP.sum(1)))
# A3 table
S78 = np.load(f"{R}/m78_cell_selection_check/out/selections.npz", allow_pickle=True); s7 = list(S78["tfs"].astype(str)); si = [s7.index(t) for t in TFS]; ch = np.nanmean((np.abs(np.nan_to_num(S78["chance|all"])) >= 2).sum(2), 0)[si]; hr = np.diag(S78["half_full|all"])[si]
u = pd.read_csv(f"{R}/m78_cell_selection_check/out/units.tsv", sep="\t"); fold = u[u.selection == "all"].groupby("TF").own_gene_fold.mean().reindex(TFS).values
def frip(t):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
    if not (os.path.exists(f) and os.path.getsize(f)): return t, 0, np.nan, np.nan
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 8], names=["c", "s", "e", "q"]); P = P[(P.q >= -np.log10(.05)) & P.c.isin(CHS)]; X, n = ends(f"{FR}/TF.{t}.bed.gz"); return t, len(P), cnt(X, P.c.values.astype(str), P.s.values, P.e.values).sum() / n * 100, n
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: FQ = {r[0]: r[1:] for r in p.map(frip, TFS)}
    BA = {k: pd.read_excel(f"{R}/m84_redo/out/{k}_top1000/before_after/before_after.xlsx", sheet_name="per_TF").set_index("TF") for k in ("own", "current")}
    A3 = pd.DataFrame(dict(TF=TFS, genes_z2=T2.sum(1), times_chance=T2.sum(1) / np.maximum(ch, .5), chance_z2=ch, split_half_r=hr, on_target_fold=fold, own_reads=M8["reads"], own_peaks=[FQ[t][0] for t in TFS], frip_pct=[FQ[t][1] for t in TFS], reproducible=REP.sum(1)))
    for k in ("own", "current"): b = BA[k].reindex(TFS); A3[f"{k}_linked_pct"] = b.linked_changed_pct.values; A3[f"{k}_random_pct"] = b.random_changed_pct.values; A3[f"{k}_gap"] = b.difference.values
    COLS = ["genes_z2", "times_chance", "split_half_r", "on_target_fold", "own_reads", "own_peaks", "frip_pct", "reproducible"]; CR = []
    for k in ("own", "current"):
        for c in COLS: m = A3[[f"{k}_gap", c]].dropna(); r, p = spearmanr(m[f"{k}_gap"], m[c]); CR.append(dict(list=k, column=c, TFs=len(m), spearman=r, p=p))
    CR = pd.DataFrame(CR)
    # A2 thirds
    A2 = []
    for c, asc in (("genes_z2", False), ("split_half_r", False), ("on_target_fold", True)):
        v = A3[c].values; ok = np.isfinite(v); o = np.argsort(np.where(ok, v if asc else -v, np.inf), kind="stable"); th = np.array_split(o[:ok.sum()], 3)
        for j, w in enumerate(th):
            sel = np.zeros(NT, bool); sel[w] = True
            for k, L in LS.items(): q = per_tf(L.copy() * sel[:, None], T2, k); A2.append(pooled(q, L * sel[:, None], T2, sel, k, f"{c}: {('strongest', 'middle', 'weakest')[j]} third ({sel.sum()} TFs, {v[w].min():.3g} to {v[w].max():.3g})"))
    A2 = pd.DataFrame(A2); pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 300)
    with pd.ExcelWriter(f"{O}/gold_standard_checks.xlsx") as w: P1.to_excel(w, sheet_name="A1_pooled", index=False); A1.to_excel(w, sheet_name="A1_per_TF", index=False); RC.to_excel(w, sheet_name="A1_target_counts", index=False); A2.to_excel(w, sheet_name="A2_thirds", index=False); A3.to_excel(w, sheet_name="A3_per_TF", index=False); CR.to_excel(w, sheet_name="A3_correlations", index=False)
    print("@@A1"); print(P1.round(3).to_string(index=False)); print("reproducible targets per TF: median", np.median(REP.sum(1)), "total", int(REP.sum()), "| opposite-sign noise total", int(OPP.sum()), "| all-cell z2 total", int(T2.sum()))
    print("@@A1_PER_TF"); print(A1[A1.list.str.contains("reproducible")].round(2).to_csv(sep="\t", index=False)); print("@@A2"); print(A2.round(3).to_string(index=False)); print("@@A3_CORR"); print(CR.round(3).to_string(index=False)); print("@@A3"); print(A3.round(3).to_csv(sep="\t", index=False)); print("done")
