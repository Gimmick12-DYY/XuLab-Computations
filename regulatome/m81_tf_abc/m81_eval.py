# m81 (SPEC.md): tests 1-5 for every TF-ABC version and the references. Report only.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import rankdata
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m81_tf_abc/out"; NP = 10000
MODE = sys.argv[1] if len(sys.argv) > 1 else ""; DN = MODE.startswith("dn"); D = np.load(f"{O}/tf_abc{'_dn' if DN else ''}.npz", allow_pickle=True); P = list(D["tfs"].astype(str)); F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); ix = np.array([P.index(t) for t in TFS]); SET = F["tf_set"].astype(str); OK = F["OK"]; Z = np.nan_to_num(F["Z"]); NT, NG = OK.shape; assert (D["genes"].astype(str) == F["genes"].astype(str)).all()
SFX = "_top25_side"; AB = F["FA"][:, :, list(F["abc_names"].astype(str)).index("abc_sum")].astype(float); in63 = np.ones(NT, bool); K10, K50 = [np.load(f"{R}/m75_simple_binding_correlation/out/binding_counts.npz", allow_pickle=True)["X"][:, k].astype(float) for k in (1, 2)]; L1 = (F["FA"][:, :, 0] > 0) & OK
if MODE in ("allcells", "dn"):  # amendment 2: the all-cell benchmark (m82), main table
    M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS = M8["tfs"].astype(str); ix = np.array([P.index(t) for t in TFS]); SET = M8["tf_set"].astype(str); OK = M8["OK"]; Z = np.nan_to_num(M8["Z"]).astype(float); NT, NG = OK.shape; AB = M8["abc_sum"].astype(float); in63 = M8["in_63"]; K10, K50 = M8["reads_10kb"].astype(float), M8["reads_50kb"].astype(float); L1 = M8["links"]; SFX = ""
n1 = L1.sum(1); NN = np.where(n1 > 0, n1, int(np.median(n1[n1 > 0]))); BROAD = np.isin(TFS, ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"])
ALL = f"all {NT}"; GR = {"with Stage 1 links": n1 > 0, ALL: np.ones(NT, bool), "the 63": in63, "dev": (SET == "development"), "test": (SET == "heldout"), "dev, with links": (SET == "development") & (n1 > 0), "test, with links": (SET == "heldout") & (n1 > 0), "broad": BROAD, "without links": n1 == 0}
VERS = [f"{e} {a}" for e in ("E-atac", "E-peak", "E-bin") for a in ("A-own", "A-ownK27")]
if DN: VERS = [f"{e} {t} {a}" for e in ("E-dn", "E-dnbin") for t in ("sub", "fe") for a in ("A-dn", "A-dnK27", "A-ownxdn")]; SFX = "_dn" + SFX  # amendment 4
SC = {"ref: summed ABC of linked elements": AB * L1, "ref: reads within 10 kb": K10, "ref: reads within 50 kb": K50} | {v: D[f"{v}|S"][ix] for v in VERS}
def top(S):  # N genes with the largest score; ties at random
    M = np.zeros((NT, NG), bool); rng = np.random.default_rng(20261214)
    for i in range(NT): g = np.flatnonzero(OK[i] & ((S[i] > 0) | (not DN))); M[i, g[np.lexsort((rng.random(len(g)), -S[i, g]))[:NN[i]]]] = True
    return M
LI = {"Stage 1 links": L1} | {f"{v}, top N": top(SC[v]) for v in SC if v != "ref: summed ABC of linked elements"}
for v in VERS:
    for b, fl in enumerate((2, 5, 10)): LI[f"{v}, share 0.02, {'peak' if v.endswith(('A-dn', 'A-dnK27')) and b == 0 else f'reads {fl}'}"] = D[f"{v}|LS"][ix][:, 1, b] & OK
    if v.endswith(("A-dn", "A-dnK27")): LI[f"{v}, share 0.02, peak, + 10 kb (Stage 1 rule)"] = (D[f"{v}|LS"][ix][:, 1, 0] | D["W10"][ix]) & OK
T = {c: (np.abs(Z) >= c) & OK for c in (2, 3)}
def swaps(name):
    Lm = LI[name]; rows = np.flatnonzero(Lm.any(1)); rng = np.random.default_rng(20261211); k = len(rows); S = [np.flatnonzero(Lm[j]) for j in rows]; out = []
    def trade():
        a, b = rng.choice(k, 2, replace=False); x, y = S[a], S[b]; ao = np.setdiff1d(x, y, assume_unique=True); bo = np.setdiff1d(y, x, assume_unique=True)
        if not len(ao) or not len(bo): return
        ab = np.intersect1d(x, y, assume_unique=True); pool = np.concatenate([ao, bo]); rng.shuffle(pool); S[a] = np.sort(np.concatenate([ab, pool[:len(ao)]])); S[b] = np.sort(np.concatenate([ab, pool[len(ao):]]))
    for _ in range(20000): trade()
    for _ in range(1000):
        for _ in range(300): trade()
        out.append([[T[c][j, S[a]].sum() for a, j in enumerate(rows)] for c in (2, 3)])
    W = np.zeros((1000, 2, NT)); W[:, :, rows] = np.array(out); r = []
    for gn, g in GR.items():
        for q, c in enumerate((2, 3)):
            h = (Lm & T[c])[g].sum(); u = W[:, q, g].sum(1); l = Lm[g].sum(); r.append(dict(list=name, TFs=gn, n_TFs=int(g.sum()), cutoff=c, genes_median=np.median(Lm[g].sum(1)), links=l, targets=T[c][g].sum(), in_both=h, precision=100 * h / max(l, 1), recall=100 * h / T[c][g].sum(), base_rate=100 * T[c][g].sum() / OK[g].sum(), swap_mean=u.mean(), observed_over_swap=h / u.mean() if u.mean() else np.nan, p=(1 + (u >= h).sum()) / 1001))
    return r
def matrix(a):
    v, yn = a; M = np.full((NT, NT), np.nan); Y = Z if yn == "signed z" else np.abs(Z)
    for i in range(NT):
        for j in range(NT): g = OK[i] & OK[j]; x = SC[v][i, g]; M[i, j] = np.corrcoef(rankdata(x), rankdata(Y[j, g]))[0, 1] if np.ptp(x) > 0 else np.nan
    return M
def diag(M, I):
    I = I[np.isfinite(M[I, I])]; q = M[np.ix_(I, I)]; m = len(I); d0 = np.trace(q) / m; tot = q.sum(); rng = np.random.default_rng(20261214); pm = np.array([q[np.arange(m), rng.permutation(m)].mean() for _ in range(NP)]); rk = 1 + (q > np.diag(q)[:, None]).sum(1); ot = (tot - m * d0) / (m * (m - 1)); return dict(n_TFs=m, own=d0, others=ot, gap=d0 - ot, p_own_larger=(1 + (pm >= d0 - 1e-12).sum()) / (NP + 1), own_first=int((rk == 1).sum()), own_top5=int((rk <= 5).sum()))
if __name__ == "__main__":
    KY = [(v, y) for v in SC for y in ("signed z", "|z|")]
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: MM = dict(zip(KY, p.map(matrix, KY, chunksize=1))); T1 = pd.DataFrame([r for x in p.imap(swaps, list(LI), chunksize=1) for r in x])
    h = np.diag(np.load(f"{R}/m78_cell_selection_check/out/selections.npz")["half_full|top25" if "top25" in SFX else "half_full|all"])[ix]; ceil = np.sqrt(np.clip(2 * h / (1 + h), 0, None)); rng = np.random.default_rng(20261214); T2, T3, pt = [], [], {}
    for (v, y), M in MM.items():
        ow = np.diag(M); ot = np.array([np.nanmean(np.delete(M[i], i)) for i in range(NT)]); pt[v, y] = (ow, ot)
        for gn in (ALL, "the 63", "with Stage 1 links", "dev", "test", "broad", "without links"):
            g = np.flatnonzero(GR[gn] & np.isfinite(ow)); 
            if len(g) < 3: continue
            j = rng.integers(0, NT - 1, (NP, len(g))); j = j + (j >= g); u = np.median(M[g, j], 1); m = np.median(ow[g]); T2.append(dict(score=v, z=y, TFs=gn, n_TFs=len(g), median_rho_own=m, median_rho_others=u.mean(), lo=np.percentile(u, 2.5), hi=np.percentile(u, 97.5), own_minus_others=m - u.mean(), p_two_sided=(1 + (np.abs(u - u.mean()) >= abs(m - u.mean())).sum()) / (NP + 1), ceiling_median=np.median(ceil[g]))); T3.append(dict(score=v, z=y, TFs=gn, **diag(M, g)))
    T2, T3 = pd.DataFrame(T2), pd.DataFrame(T3)
    a = T2[(T2.z == "|z|") & (T2.TFs == ALL) & T2.score.isin(VERS)].set_index("score").own_minus_others; sw = T1[(T1.TFs == ALL) & (T1.cutoff == 2)].set_index("list").observed_over_swap; tied = [v for v in VERS if a[v] >= a.max() - .001]; best = max(tied, key=lambda v: sw[f"{v}, top N"]); print("best version by the spec rule:", best, "| within 0.001:", tied)
    A = LI[f"{best}, top N"]; pr = lambda M: 100 * (M & T[2]).sum(1) / np.maximum(M.sum(1), 1)
    T4 = pd.DataFrame(dict(TF=TFS, set=SET, broad=BROAD, list_size=NN, targets=T[2].sum(1), base_rate=100 * T[2].sum(1) / OK.sum(1), precision_stage1=np.where(n1 > 0, pr(L1), np.nan), precision_tf_abc=pr(A), precision_reads_10kb=pr(LI["ref: reads within 10 kb, top N"]), rho_signed_own=pt[best, "signed z"][0], rho_signed_others=pt[best, "signed z"][1], rho_abs_own=pt[best, "|z|"][0], rho_abs_others=pt[best, "|z|"][1], rho_abs_10kb_own=pt["ref: reads within 10 kb", "|z|"][0], jaccard_with_stage1=np.where(n1 > 0, (A & L1).sum(1) / np.maximum((A | L1).sum(1), 1), np.nan)))
    T5, TD = [], []
    for v in VERS:
        M = LI[f"{v}, top N"]; jc = ((M & L1).sum(1) / np.maximum((M | L1).sum(1), 1))[n1 > 0]; S = D[f"{v}|S"][ix]; q = (D[f"{v}|Sprom"][ix] / np.where(S > 0, S, np.nan)); T5.append(dict(version=v, jaccard_with_stage1_median=np.median(jc), lo=jc.min(), hi=jc.max(), promoter_share_of_score_median_gene=np.median(np.nanmedian(q, 1)), promoter_share_of_total=np.median(np.nansum(D[f"{v}|Sprom"][ix], 1) / S.sum(1)), elements_share_02_per_gene=np.median(D[f"{v}|n02"][ix].mean(1)))); x = D[f"{v}|dist"][ix].sum(0); TD.append(dict(version=v, links=x.sum(), **dict(zip(["<1 kb", "1-10 kb", "10-50 kb", "50-200 kb", "0.2-1 Mb", "1-5 Mb"], 100 * x / x.sum()))))
    T5, TD = pd.DataFrame(T5), pd.DataFrame(TD); TH = []
    for v in VERS:
        for a_, th in enumerate((.01, .02, .05)):
            for b, fl in enumerate((2, 5, 10)): M = D[f"{v}|LS"][ix][:, a_, b] & OK; TH.append(dict(version=v, share=th, reads=fl, element_gene_links=int(D[f"{v}|nl"][ix][:, a_, b].sum()), genes_per_TF_median=np.median(M.sum(1)), TFs_without_genes=int((M.sum(1) == 0).sum()), precision=100 * (M & T[2]).sum() / max(M.sum(), 1), recall=100 * (M & T[2]).sum() / T[2].sum(), base_rate=100 * T[2].sum() / OK.sum()))
    TH = pd.DataFrame(TH); np.savez_compressed(f"{O}/eval{SFX}.npz", tfs=TFS, best=best, **{f"{v}|{y}": M for (v, y), M in MM.items()})
    with pd.ExcelWriter(f"{O}/tf_abc_comparison{SFX}.xlsx") as w:
        for n, d in (("1_lists", T1), ("2_rank_correlation", T2), ("3_matrix_diagonal", T3), ("4_per_TF_best", T4), ("5_lists_vs_stage1", T5), ("5_link_distance", TD), ("share_thresholds", TH)): d.to_excel(w, sheet_name=n, index=False)
        pd.DataFrame({"note": ["Definitions in SPEC.md. Benchmark: " + ("top 25 % knockdown cells, 63 TFs (side table)." if "top25" in SFX else "all knockdown cells, 77 TFs (m82)."), f"Best version by the rule fixed before the numbers: {best}.", "Stage 1 links are the current ABC links plus the 10 kb rule.", "Ceiling: square root of the Spearman-Brown split-half correlation of z."]}).to_excel(w, sheet_name="notes", index=False)
    pd.set_option("display.width", 330); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 60); pd.set_option("display.max_colwidth", 60)
    q = T1[T1.TFs.isin(["with Stage 1 links", ALL, "the 63", "test, with links", "dev, with links"])]
    for n, d in (("1 |z|>=2", q[q.cutoff == 2]), ("1 |z|>=3", q[(q.cutoff == 3) & q.TFs.isin(["with Stage 1 links", ALL])]), ("1 groups", T1[(T1.cutoff == 2) & T1.TFs.isin(["broad", "without links"]) & T1.list.str.contains("top N|Stage")]), ("2", T2), ("3", T3), ("4", T4), ("5", T5), ("distance, %", TD), ("thresholds", TH)): print("\n##", n); print(d.round(4).to_string(index=False))
    print("done")
