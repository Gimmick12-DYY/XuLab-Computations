# m79 amendment 2 (SPEC.md): TF to gene edges, top 10 and top 25 linked genes per TF. Link code from m79_edges.py.
s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m79_tf_network_overview/m79_edges.py").read(); exec(s0[:s0.index("E, N = [], []")])
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); P77 = list(M8["tfs"].astype(str)); n = len(UG0); ZA = np.full((79, n), np.nan); ZT = ZA.copy()
for i, t in enumerate(P77): ZA[P79.index(t)] = np.where(M8["OK"][i], M8["Z"][i], np.nan)
for i, t in enumerate(TFS): ZT[P79.index(t)] = np.where(F["OK"][i], F["Z"][i], np.nan)
rows = []; LKA = Q["L"].astype(bool); nT = LKA.sum(0)
for a, t in enumerate(P79):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
    if not (os.path.exists(f) and os.path.getsize(f)): continue
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 6, 8, 9], names=["c", "s", "sig", "q", "off"]); P = P[P.q >= -np.log10(.05)].reset_index(drop=True)
    if not len(P): continue
    N_ = len(UG); sig = np.full(N_, -1.0); pr = np.zeros(N_, bool); di = np.zeros(N_, bool); c5, p5, sg = P.c.values.astype(str), (P.s + P.off).values.astype(int), P.sig.values.astype(float); e = elem_of(c5, p5)
    for j in np.flatnonzero(e >= 0):
        r = by.get(e[j])
        if r is None: continue
        g = Lg[r]; pr[g[Ls[r]]] = True; di[g[~Ls[r]]] = True; sig[g] = np.maximum(sig[g], sg[j])
    for ch in np.unique(c5):
        if ch not in TB: continue
        tp, ix = TB[ch]; mm = np.flatnonzero(c5 == ch); a_ = np.searchsorted(tp, p5[mm] - 10000); b_ = np.searchsorted(tp, p5[mm] + 10000, side="right")
        for j, aa, bb in zip(mm, a_, b_): g = ix[aa:bb]; sig[g] = np.maximum(sig[g], sg[j])
    lk = sig[:n] >= 0; assert (lk == LKA[a]).all(), t; g = np.flatnonzero(lk); g = g[np.argsort(-sig[g], kind="stable")][:25]
    for k, j in enumerate(g): rows.append(dict(TF=t, gene=UG[j], rank=k + 1, type="p" if pr[j] else "a" if di[j] else "t", peak_signal=sig[j], z_all_cells=ZA[a, j], z_top25=ZT[a, j], tf_i=a, gene_i=j))
E = pd.DataFrame(rows); cl = lambda z: np.select([np.isnan(z), z >= 2, z <= -2], ["x", "u", "d"], "n"); E["call"] = cl(E.z_all_cells.values); E["call_top25"] = cl(E.z_top25.values); C = []
for K in (10, 25):
    q = E[E["rank"] <= K]; v = q.gene.value_counts(); r = dict(set=f"K{K}", TFs=q.TF.nunique(), edges=len(q), genes=len(v), **{f"genes_ge{c}_TFs": int((v >= c).sum()) for c in (2, 3, 5)}, promoter=int((q.type == "p").sum()), abc_distal=int((q.type == "a").sum()), within_10kb=int((q.type == "t").sum()))
    for nm, Z_ in (("all_cells", ZA), ("top25", ZT)):
        z = Z_[q.tf_i, q.gene_i]; ok = np.isfinite(z); ref = []
        for a, h in q[ok].groupby("tf_i"): o = np.isfinite(Z_[a]); o[h.gene_i.values] = False; ref += [np.mean(np.abs(Z_[a][o]) >= 2)] * len(h)
        r |= {f"tested_{nm}": int(ok.sum()), f"up_{nm}": int((z[ok] >= 2).sum()), f"down_{nm}": int((z[ok] <= -2).sum()), f"changed_pct_{nm}": 100 * np.mean(np.abs(z[ok]) >= 2), f"same_TFs_other_genes_pct_{nm}": 100 * np.mean(ref)}
    C.append(r)
C = pd.DataFrame(C); pan = set(need); vc = {K: E[E["rank"] <= K].gene.value_counts() for K in (10, 25)}; GT = pd.DataFrame(dict(gene=sorted(set(E.gene)))); GT["n_TFs_all_links"] = GT.gene.map(dict(zip(UG0, nT))); GT["n_TFs_K10"] = GT.gene.map(vc[10]).fillna(0).astype(int); GT["n_TFs_K25"] = GT.gene.map(vc[25]).astype(int); GT["is_panel_TF"] = GT.gene.isin(pan).astype(int); GT = GT.sort_values(["n_TFs_K10", "n_TFs_all_links", "gene"], ascending=[False, False, True])
o = np.argsort(-nT, kind="stable")[:30]; TOP = pd.DataFrame(dict(gene=UG0[o], n_TFs=nT[o], is_panel_TF=np.isin(UG0[o], list(pan)).astype(int))); print("genes linked by the 30th count:", int((nT == nT[o[-1]]).sum()), "; median TFs per gene", np.median(nT))
E = E.drop(columns=["tf_i", "gene_i"]); E.to_csv(f"{O79}/tf_gene_edges_K25.tsv", sep="\t", index=False); GT.to_csv(f"{O79}/tf_gene_genes.tsv", sep="\t", index=False); pd.DataFrame(dict(TF=P79, linked_genes=LKA.sum(1), broad=[int(t in BROAD) for t in P79])).to_csv(f"{O79}/tf_gene_tfs.tsv", sep="\t", index=False)
with pd.ExcelWriter(f"{O79}/tf_gene_network.xlsx") as w: [d.to_excel(w, sheet_name=k, index=False) for k, d in (("counts", C), ("edges_K10", E[E["rank"] <= 10]), ("edges_K25", E), ("genes_K25", GT), ("most_linked_genes", TOP))]
print(C.T.round(2).to_string(header=False)); print(TOP.to_string(index=False)); print("done")
