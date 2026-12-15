# m85 (SPEC.md) step 2: bulk single-TF knockdowns in HEK293 / HEK293T as a second gold standard.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import ttest_ind, fisher_exact, spearmanr
def bh(p):  # Benjamini-Hochberg
    p = np.asarray(p, float); o = np.argsort(p); q = p[o] * len(p) / np.arange(1, len(p) + 1); r = np.empty(len(p)); r[o] = np.minimum(np.minimum.accumulate(q[::-1])[::-1], 1); return r
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m85_weak_signal/out"; BA = "/work/users/d/y/dyy12/XuLab/data/benchmark_alternatives"; os.makedirs(O, exist_ok=True)
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS = list(M8["tfs"].astype(str)); G = M8["genes"].astype(str); OK = M8["OK"]; Z = np.nan_to_num(M8["Z"]); gi = pd.Series(np.arange(len(G)), index=G)
LS = {k: (np.load(f"{R}/m84_redo/out/{k}_top1000/features.npz", allow_pickle=True)["FA"][:, :, 0] > 0) & OK for k in ("own", "current")}
CH = np.load(f"{O}/chip_abc_lists.npz", allow_pickle=True) if os.path.exists(f"{O}/chip_abc_lists.npz") else {}
def de_znf507():
    C = pd.read_csv(f"{BA}/geo/ZNF507/GSE172285_Raw_gene_counts_matrix.txt.gz", sep="\t", index_col=0); mp = pd.read_csv(f"{BA}/geo/EZH2/GSE214777_RNASeq_shEZH2_DESeq2Results_NoWnt.tabular.txt.gz", sep="\t", usecols=["ENSEMBL", "SYMBOL"]).dropna().drop_duplicates("ENSEMBL").set_index("ENSEMBL").SYMBOL  # Ensembl -> symbol table only
    C = C[["wt-1", "wt-2", "znf507-1", "znf507-2"]]; cpm = C / C.sum() * 1e6; k = (cpm >= 1).sum(1) >= 2; L = np.log2(cpm[k] + 1); t = ttest_ind(L[["znf507-1", "znf507-2"]], L[["wt-1", "wt-2"]], axis=1, equal_var=False)
    D = pd.DataFrame(dict(gene=mp.reindex(L.index).values, log2fc=(L[["znf507-1", "znf507-2"]].mean(1) - L[["wt-1", "wt-2"]].mean(1)).values, p=t.pvalue)).dropna(subset=["gene"]); D["p"] = D.p.fillna(1); D["padj"] = bh(D.p)
    D = D.sort_values("p").drop_duplicates("gene"); D["target"] = (D.log2fc.abs() >= .58) & (D.padj < .05); rule = "|log2FC| >= 0.58 and BH padj < 0.05 (Welch t on log2 CPM, 2 vs 2)"
    if D.target.sum() < 50: D["target"] = D.log2fc.abs() >= 1; rule = "|log2FC| >= 1, no p filter (fewer than 50 passed padj < 0.05)"
    return D, rule, "CRISPR/Cas9 knockout, HEK293, GSE172285, 2 vs 2"
def de_rela():
    D = pd.read_csv(f"{BA}/knocktf/knocktf_v2_panel_TFs.tsv", sep="\t"); D = D[D.Sample_ID == "DataSet_01_30"].rename(columns={"Gene": "gene", "Log2FC": "log2fc", "P_value": "p", "Corrected_P": "padj"}); D[["log2fc", "p", "padj", "up_down"]] = D[["log2fc", "p", "padj", "up_down"]].astype(float); assert D[["log2fc", "p", "padj"]].notna().all().all(); D = D.sort_values("p").drop_duplicates("gene")
    D["target"] = (D.log2fc.abs() >= .58) & (D.padj < .05); rule = "|log2FC| >= 0.58 and corrected p < 0.05 (KnockTF)"
    if D.target.sum() < 50: D["target"] = D.up_down.isin([1, 2]) & (D.log2fc.abs() >= .58); rule = "KnockTF up / down call with |log2FC| >= 0.58 (fewer than 50 passed corrected p < 0.05)"
    return D[["gene", "log2fc", "p", "padj", "target"]], rule, "siRNA, HEK293, GSE1676 (KnockTF DataSet_01_30, microarray)"
rows, gold, info = [], [], []
for t, fn in (("ZNF507", de_znf507), ("RELA", de_rela)):
    D, rule, src = fn(); i = TFS.index(t); D = D[D.gene.isin(G)]; ix = gi[D.gene].values; m = OK[i, ix]; D, ix = D[m], ix[m]; U = np.zeros(len(G), bool); U[ix] = True; B = np.zeros(len(G), bool); B[ix[D.target.values]] = True; fc = np.full(len(G), np.nan); fc[ix] = D.log2fc.values
    info.append(dict(TF=t, source=src, target_rule=rule, genes_measured_and_tested=int(U.sum()), targets=int(B.sum()), base=100 * B.sum() / U.sum()))
    L = {"own binding top 1,000": LS["own"][i], "current ABC top 1,000": LS["current"][i]}
    for k in [k for k in (CH.files if hasattr(CH, "files") else []) if k.endswith(f"|{t}")]: L[k.split("|")[0]] = CH[k]
    for nm, M in L.items():
        M = M & U; n = int(M.sum()); h = int((M & B).sum()); nl = np.flatnonzero(U & ~M); rng = np.random.default_rng(20261214 + i); s = np.array([100 * B[rng.choice(nl, n, replace=False)].mean() for _ in range(1000)]) if 10 <= n <= len(nl) else np.full(1, np.nan); a = 100 * h / n if n else np.nan
        rows.append(dict(TF=t, list=nm, genes=n, in_both=h, targets=int(B.sum()), base=100 * B.sum() / U.sum(), precision=a, recall=100 * h / B.sum() if B.sum() else np.nan, random_changed=np.median(s), random_lo=np.nanpercentile(s, 2.5), random_hi=np.nanpercentile(s, 97.5), p=(1 + (s >= a).sum()) / (len(s) + 1), gap=a - np.median(s)))
    for c in (2, 3):
        P = U & (np.abs(Z[i]) >= c); tb = [[int((B & P).sum()), int((B & ~P & U).sum())], [int((~B & P & U).sum()), int((~B & ~P & U).sum())]]; o, pf = fisher_exact(tb, alternative="greater"); both = np.flatnonzero(B & P); r, pr = spearmanr(fc[U], Z[i, U])
        gold.append(dict(TF=t, perturbseq_cutoff=f"|z| >= {c}", bulk_targets=int(B.sum()), perturbseq_targets=int(P.sum()), shared=tb[0][0], expected=B.sum() * P.sum() / U.sum(), odds_ratio=o, p=pf, spearman_log2fc_z=r, spearman_p=pr, same_direction_of_shared=100 * (np.sign(fc[both]) == np.sign(Z[i, both])).mean() if len(both) else np.nan))
I, T, GS = map(pd.DataFrame, (info, rows, gold)); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
with pd.ExcelWriter(f"{O}/bulk_knockdowns.xlsx") as w: I.to_excel(w, sheet_name="datasets", index=False); T.to_excel(w, sheet_name="lists", index=False); GS.to_excel(w, sheet_name="vs_perturbseq", index=False)
print("@@DATASETS"); print(I.to_string(index=False)); print("@@LISTS"); print(T.round(3).to_string(index=False)); print("@@GOLD"); print(GS.round(4).to_string(index=False)); print("done")
