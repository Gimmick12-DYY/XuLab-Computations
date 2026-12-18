# m84 (SPEC.md, "Added: own peaks as the only regions, up to 2 Mb, and the imputed data"): unmasked imputed sites as the only regions, activity sqrt(imputed signal x mark), 100 kb and 2 Mb.
src_h = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_histone_build.py").read(); exec(src_h[:src_h.index("\ndef job(t):")]); REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; DI = {"100 kb": 1e5, "2 Mb": 2e6}; SN = {"imp": "imputed unmasked, current sites", "impstd": "imputed unmasked, p 1e-5 and q 1e-2"}; VN = {"ac": "x H3K27ac", "me3": "x H3K27me3"}
def job(t):
    f = f"{UW}/{t.lower()}/{VER['unmasked']}"
    if not os.path.exists(f): return t, {}, []
    i = TFS.index(t); m = sp.load_npz(f).tocsr(); r = np.diff(m.indptr).astype(np.int64); del m; n = int(r.sum()); o, rows = {}, []; D = pd.read_csv(f"{OB}/imputed_sites/{t}.summits.tsv.gz", sep="\t"); K = D[(D.p > 5) & (D.q > 2)]; st = np.zeros(len(BC), bool); st[K.bin.values] = True
    for src, s in (("imp", MAP & (r >= int(CT_["unmasked|cutoff_cells"][t]))), ("impstd", MAP & st)):
        ix = np.flatnonzero(s)
        if len(ix): E = bins_el(ix); q_ = E["d"] <= 2e6; g, e, d, C, kp = E["g"][q_], E["el"][q_], E["d"][q_], E["C"][q_], E["keep"][q_]; a = r[ix] / n * 1e6
        for v in ("ac", "me3"):
            act = np.sqrt(a * rpm(v, E["c"], E["s"], E["e"])) if len(ix) else np.zeros(0)
            for dn, lim in DI.items():
                q = dict(TF=t, binding=SN[src], activity=VN[v], distance=dn, regions=len(ix), links=0, linked_genes=0, tested_genes=int(OK[i].sum()), regions_without_mark_reads=int((act == 0).sum()), genes_best_link_over_100kb=0, genes_with_any_active_region=0); M = np.zeros(nG, bool)
                if len(ix):
                    w = act[e] * C * (d <= lim); S = np.bincount(g, w, nG); sh = w / np.where(S[g] > 0, S[g], 1); k = kp & (w > 0) & (sh >= .02); M[g[k]] = True; M &= OK[i]; kt = np.flatnonzero(k & OK[i][g]); nr = np.bincount(g, w > 0, nG)[M]; an = np.zeros(nG, bool); an[g[kp & (w > 0)]] = True
                    if len(kt): z = kt[np.lexsort((d[kt], -sh[kt], g[kt]))]; b = z[np.r_[True, g[z][1:] != g[z][:-1]]]; q["genes_best_link_over_100kb"] = int((d[b] > 1e5).sum())
                    q.update(links=len(kt), linked_genes=int(M.sum()), genes_with_any_active_region=int((an & OK[i]).sum()), linked_genes_with_one_region_pct=100 * (nr == 1).mean() if M.any() else np.nan)
                q["linked_pct"] = 100 * q["linked_genes"] / q["tested_genes"]; o[f"{src}|{v}|{dn}"] = M; rows.append(q)
    print(t, flush=True); return t, o, rows
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 12)) as p: RS = p.map(job, TFS, chunksize=1)
    L_ = {f"{s}|{v}|{d}": np.zeros((len(TFS), nG), bool) for s in SN for v in VN for d in DI}
    for t, o, _ in RS:
        for k, M in o.items(): L_[k][TFS.index(t)] = M
    np.savez_compressed(f"{OB}/lists_peak_regions_imputed.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L_); D = pd.DataFrame([q for x in RS for q in x[2]]); D.to_csv(f"{OB}/counts_peak_regions_imputed.tsv", sep="\t", index=False); print("@@SIZES")
    for (b, v, dn), q in D.groupby(["binding", "activity", "distance"]):
        for n, ts in (("18 ChIP TFs", CT), ("76 TFs", TFS), ("7 repressive TFs", REP)):
            if (v == VN["me3"]) == (n == "7 repressive TFs") or v == VN["ac"]: z = q[q.TF.isin(ts) & (q.linked_genes > 0)]; print(f"{n}|{b}|{v}|{dn}|TFs {len(z)}|regions {z.regions.median():.0f}|genes {z.linked_genes.median():.0f} ({z.linked_genes.min()}-{z.linked_genes.max()})|{z.linked_pct.median():.1f} %|over half {int((z.linked_pct > 50).sum())}|any region {z.genes_with_any_active_region.median():.0f}|one region {z.linked_genes_with_one_region_pct.median():.1f} %|best link over 100 kb {100 * z.genes_best_link_over_100kb.sum() / z.linked_genes.sum():.1f} %")
    print("done")
