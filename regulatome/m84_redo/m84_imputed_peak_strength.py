# m84 (SPEC.md, "Added: the same for the imputed data, peak strength as the signal"), step 2: imputed MACS2 peaks as regions, activity sqrt(peak strength x mark), next to the same with cell counts.
src_h = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_histone_build.py").read(); exec(src_h[:src_h.index("\ndef job(t):")]); REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; DI = {"100 kb": 1e5, "500 kb": 5e5, "2 Mb": 2e6}; SN = {"impq": "imputed unmasked, q 0.05", "impstd": "imputed unmasked, p 1e-5 and q 1e-2"}; VN = {"ac": "x H3K27ac", "me3": "x H3K27me3"}; SV = {"100 kb": "", "2 Mb": "", "500 kb": "_500kb"}
def job(t):
    f = f"{OB}/imputed_sites_signal/{t}.summits.tsv.gz"
    if not os.path.exists(f): return {}, []
    i = TFS.index(t); D = pd.read_csv(f, sep="\t"); out, rows = {}, []
    for src, K in (("impq", D[D.q >= -np.log10(.05)]), ("impstd", D[(D.p > 5) & (D.q > 2)])):
        K = K[MAP[K.bin.values]]
        if not len(K): continue
        z = K.groupby("bin").agg(signal=("signal", "max"), cells=("cells", "max")); ix = z.index.values; E = bins_el(ix); q_ = E["d"] <= 2e6; g, e, d, C, kp = E["g"][q_], E["el"][q_], E["d"][q_], E["C"][q_], E["keep"][q_]; sg = z.signal.values / np.median(z.signal.values); assert (sg > 0).all()
        for v in VN:
            hm = rpm(v, E["c"], E["s"], E["e"])
            for dn, lim in DI.items():
                M = []
                for a in (sg, z.cells.values.astype(float)): w = np.sqrt(a * hm)[e] * C * (d <= lim); S = np.bincount(g, w, nG); sh = w / np.where(S[g] > 0, S[g], 1); k = kp & (w > 0) & (sh >= .02) & OK[i][g]; m = np.zeros(nG, bool); m[g[k]] = True; M.append((m, int(k.sum())))
                m, o = M[0][0], M[1][0]; out[t, src, v, dn] = m
                if src == "impstd": assert (o == (np.load(f"{OB}/lists_peak_regions_imputed{SV[dn]}.npz", allow_pickle=True)[f"impstd|{v}|{dn}"][i] & OK[i])).all(), (t, v, dn)
                rows.append(dict(TF=t, binding=SN[src], activity=VN[v], distance=dn, regions=len(ix), links=M[0][1], linked_genes=int(m.sum()), linked_pct=100 * m.sum() / OK[i].sum(), linked_genes_with_cell_counts=int(o.sum()), genes_gained=int((m & ~o).sum()), genes_lost=int((o & ~m).sum())))
    print(t, flush=True); return out, rows
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 20)) as p: RS = p.map(job, TFS, chunksize=1)
    L_ = {f"{s}|{v}|{d}": np.zeros((len(TFS), nG), bool) for s in SN for v in VN for d in DI}
    for o, _ in RS:
        for (t, s, v, d), m in o.items(): L_[f"{s}|{v}|{d}"][TFS.index(t)] = m
    np.savez_compressed(f"{OB}/lists_imputed_peak_strength.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L_); D = pd.DataFrame([r for _, x in RS for r in x]); D.round(3).to_csv(f"{OB}/imputed_peak_strength_per_TF.tsv", sep="\t", index=False); PO = []
    for n, ts, v in (("76 TFs", TFS, "ac"), ("18 ChIP TFs", CT, "ac"), ("7 repressive TFs", REP, "me3")):
        for s in SN:
            for d in DI: z = D[(D.binding == SN[s]) & (D.activity == VN[v]) & (D.distance == d) & D.TF.isin(ts) & (D.linked_genes > 0)]; PO.append(dict(TFs=n, binding=SN[s], activity=VN[v], distance=d, n_TFs=len(z), median_peaks=z.regions.median(), with_peak_strength=z.linked_genes.median(), smallest=z.linked_genes.min(), largest=z.linked_genes.max(), linked_pct=z.linked_pct.median(), with_cell_counts=z.linked_genes_with_cell_counts.median(), pairs=int(z.linked_genes.sum()), pairs_with_cell_counts=int(z.linked_genes_with_cell_counts.sum()), gained=int(z.genes_gained.sum()), lost=int(z.genes_lost.sum())))
    PO = pd.DataFrame(PO).round(1); PO.to_csv(f"{OB}/imputed_peak_strength_pooled.tsv", sep="\t", index=False); print("cell counts with the standard peaks give the saved lists"); print("@@SIZES"); print(PO.to_csv(sep="|", index=False)); print("done")
