# m84 amendment 3 (SPEC.md): final link tables, top 1,000 genes per TF. Writes out/own_top1000 and out/current_top1000.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/out"; N = 1000; K = np.load(f"{R}/list_rules/ranks.npz", allow_pickle=True)
for lk, nm in (("own", "Own binding"), ("current", "Current ABC")):
    O = f"{R}/{lk}_top1000"; os.makedirs(O, exist_ok=True); F = dict(np.load(f"{R}/{lk}/features.npz", allow_pickle=True)); T, G = F["tfs"].astype(str), F["genes"].astype(str); assert (K["tfs"].astype(str) == T).all() and (K["genes"].astype(str) == G).all(); X = pd.read_csv(f"{R}/{lk}/links.tsv.gz", sep="\t"); gi = pd.Series(range(len(G)), index=G); X["g"] = gi.reindex(X.gene).values; AN = list(F["abc_names"].astype(str)); RK, SC, TIE, RND = {}, {}, [], []
    for t, x in X.groupby("TF"):
        s = np.bincount(x.g, x.share.fillna(0), len(G))
        if t in T: i = list(T).index(t); r = K[nm][i].copy(); a, b = F["FA"][i, :, AN.index("abc_sum")].astype(float), F["FA"][i, :, AN.index("signal_max")]
        else:
            b = np.zeros(len(G)); np.maximum.at(b, x.g.values, x.own_reads.values); own = G == t; l = np.flatnonzero((np.bincount(x.g, minlength=len(G)) > 0) & ~own); rng = np.random.default_rng(20261214); a = s; o = l[np.lexsort((rng.random(len(l)), -b[l], -np.round(a[l], 6)))]; r = np.zeros(len(G), int); r[o] = np.arange(1, len(o) + 1)
        RK[t], SC[t] = r, a
        if r.max() > N:
            p, q = [np.flatnonzero(r == k)[0] for k in (N, N + 1)]
            if np.round(a[p], 6) == np.round(a[q], 6): TIE.append(t); RND += [t] if b[p] == b[q] else []
    n0 = len(X); X["gene_rank"] = [0] * n0; X["gene_score"] = 0.0
    for t, j in X.groupby("TF").groups.items(): X.loc[j, "gene_rank"] = RK[t][X.g[j]]; X.loc[j, "gene_score"] = SC[t][X.g[j]].round(5)
    drop0 = int((X.gene_rank == 0).sum()); Y = X[(X.gene_rank >= 1) & (X.gene_rank <= N)].sort_values(["TF", "gene_rank", "chrom", "start"], kind="stable"); C = ["TF", "chrom", "start", "end", "gene", "TSS", "share", "own_reads", "distance", "own_promoter", "gene_score", "gene_rank"] + (["rule"] if "rule" in Y else []); Y[C].to_csv(f"{O}/links.tsv.gz", sep="\t", index=False)
    keep = np.array([(RK.get(t, np.zeros(len(G), int)) >= 1) & (RK.get(t, np.zeros(len(G), int)) <= N) for t in T]); FA = F["FA"]; assert ((FA[:, :, 0] > 0) == np.array([RK.get(t, np.zeros(len(G), int)) > 0 for t in T])).all(); no = np.zeros(FA.shape[2], FA.dtype); no[[8, 9]] = 1e6; FA[~keep] = no; F["FA"] = FA; np.savez_compressed(f"{O}/features.npz", **F)
    P79 = [l.strip() for l in open(f"{R}/../../m1_binding/v2/tfs.txt") if l.strip()]; KM = np.array([(RK[t] >= 1) & (RK[t] <= N) if t in RK else np.zeros(len(G), bool) for t in P79]); np.savez_compressed(f"{O}/keep.npz", tfs=np.array(P79), genes=G, keep=KM)
    if lk == "own":
        os.makedirs(f"{O}/links_npz", exist_ok=True)
        for t in P79:
            z = np.load(f"{R}/../../m81_tf_abc/out/links/{t}.E-peak.A-own.npz"); k = (z["reads"] >= 5) & (z["share"] >= .02) & KM[P79.index(t)][z["gene"]]; np.savez_compressed(f"{O}/links_npz/{t}.npz", **{q: z[q][k] for q in z.files}); assert k.sum() == (Y.TF == t).sum(), t
    n = keep.sum(1); pt = Y.groupby("TF").gene.nunique(); Q = Y[Y.TF.isin(T)]
    print("@@", lk, "| links before", n0, "of which own gene", drop0, "| element-gene links", len(Y), "TF-gene pairs", int(pt.sum()), "TFs", len(pt), "genes per TF median", pt.median(), "min", pt.min(), "max", pt.max(), "distinct genes", Y.gene.nunique(), "distinct elements", len(Y[["chrom", "start", "end"]].drop_duplicates()), "own-promoter links", int(Y.own_promoter.sum()), "elements per gene", round(len(Y) / pt.sum(), 2))
    print("77 TFs: links", len(Q), "pairs", int(n.sum()), "TFs", int((n > 0).sum()), "shorter than 1,000", int(((n > 0) & (n < N)).sum()), "| ties across rank 1,000", len(TIE), TIE, "settled by the random order", RND, "| TFs without a list", sorted(set(P79) - set(pt.index)), "| not in the benchmark", sorted(set(P79) - set(T)))
print("done")
