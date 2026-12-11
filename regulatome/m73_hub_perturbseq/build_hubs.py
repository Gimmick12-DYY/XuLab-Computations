# m73 step 1 (SPEC.md): hub gene matrices from Figure 3 modules. No Perturb-seq data read here.
import glob, os
from itertools import combinations
import numpy as np, pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; B = f"{R}/m73_hub_perturbseq"; O = f"{B}/work"; os.makedirs(O, exist_ok=True)
NB = f"{R}/m2c_abc_canonical/results/HEK293T_hicfixed"
UG = np.load(f"{R}/m9_abc_diagnosis/work/responses_arm2.npz", allow_pickle=True)["genes"].astype(str); NG = len(UG); gi = {g: k for k, g in enumerate(UG)}
GL = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss"]).drop_duplicates("name", keep="last").set_index("name").reindex(UG)
TC, TP = GL.chr.values.astype(str), GL.tss.values.astype(float)
TB = {}
for ch in np.unique(TC):
    idx = np.flatnonzero(TC == ch); o = np.argsort(TP[idx]); TB[ch] = (TP[idx][o], idx[o])
PAD = 1000  # gene named when a region lies within +-1 kb of its TSS (Fig 3 rule)
def genes_of(r):
    c, se = r.split(":"); s, e = map(int, se.split("-"))
    if c not in TB: return []
    tp, ix = TB[c]; a = np.searchsorted(tp, s - PAD); b = np.searchsorted(tp, e + PAD, side="right"); return list(ix[a:b])
mid = lambda r: np.mean(list(map(int, r.split(":")[1].split("-"))))
# Arm B: each TF's own modules with >= 1 edge > 25 kb (Fig 3 panel d module set)
files = {os.path.basename(os.path.dirname(f)): f for f in glob.glob(f"{X}/cobinding/results/ourrun_k50/*/cliques.tsv")}
files["RBBP4"] = f"{X}/cobinding/results/RBBP4_sweep_k50_i10000_s555/cliques.tsv"
TF79 = sorted(files); OWN = {}; rows = []
for t in TF79:
    d = pd.read_csv(files[t], sep="\t", usecols=["clique_id", "regions"]); gs = set(); nm = 0; nr = set()
    for r in d.itertuples():
        rr = str(r.regions).split(";")
        if not any(abs(mid(a) - mid(b)) > 25e3 for a, b in combinations(rr, 2)): continue
        nm += 1; nr.update(rr)
        for x in rr: gs.update(genes_of(x))
    OWN[t] = gs; rows.append({"tf": t, "modules_with_edge_gt25kb": nm, "module_regions": len(nr), "module_genes_tss1kb": len(gs)})
pd.DataFrame(rows).to_csv(f"{O}/own_module_genes_per_tf.tsv", sep="\t", index=False)
MB = np.zeros((len(TF79), NG), bool)
for i, t in enumerate(TF79): MB[i, sorted(OWN[t])] = True
# Arm A: shared module edges (same two merged regions in >= 2 TFs' modules; Fig 3 panel f table, 770 edges)
E = pd.read_csv(f"{X}/paper_figures/figure3/source_data/f_top_shared_module_edges.tsv", sep="\t")
def hubmat(Ed):
    M = np.zeros((len(TF79), NG), bool); er = []
    for e in Ed.itertuples():
        g = sorted(set(genes_of(e.region1)) | set(genes_of(e.region2))); ts = [t for t in e.tfs.split(",") if t in TF79]
        for t in ts: M[TF79.index(t), g] = True
        er.append({"region1": e.region1, "region2": e.region2, "distance_kb": e.distance_kb, "n_tfs": e.n_tfs, "tfs": e.tfs, "genes": ",".join(UG[g])})
    return M, pd.DataFrame(er)
MA, EA = hubmat(E[E.distance_kb > 25]); MA2, EA2 = hubmat(E)
EA.to_csv(f"{O}/shared_edges_gt25kb_genes.tsv", sep="\t", index=False); EA2.to_csv(f"{O}/shared_edges_all_genes.tsv", sep="\t", index=False)
np.savez_compressed(f"{O}/hub_matrices.npz", tfs=np.array(TF79), genes=UG, A_gt25kb=MA, A_all=MA2, B_own=MB)
for nm, M in (("A shared edges > 25 kb", MA), ("A2 all shared edges", MA2), ("B own modules", MB)):
    print(nm, "| edges", len(EA) if nm.startswith("A ") else (len(EA2) if nm.startswith("A2") else "-"), "| TF-gene pairs", int(M.sum()), "| genes", int(M.any(0).sum()), "| TFs with >=1 gene", int(M.any(1).sum()), "| median genes/TF (TFs with any)", float(np.median(M.sum(1)[M.any(1)])), flush=True)
