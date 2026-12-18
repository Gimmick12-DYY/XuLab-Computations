# m84 (SPEC.md, "Added: our peaks, not reads, as the binding signal"): own peaks as regions, activity sqrt(peak strength x mark), no reads of ours.
src_p = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_peak_regions_100kb.py").read(); exec(src_p[:src_p.index("def one(a_):")].replace("LIM = 1e5", "LIM = 2e6")); DN = {"100 kb": ("100kb", 1e5), "500 kb": ("500kb", 5e5), "2 Mb": ("2mb", 2e6)}
def job(a_):
    t, src = a_; i = TFS.index(t); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; out, rows = {}, []
    if not (os.path.exists(f) and os.path.getsize(f)): return out, rows
    P = pd.read_csv(f, sep="\t", header=None); P = P[(P[7] > 5) & (P[8] > 2)] if src == "std" else P[P[8] >= -np.log10(.05)]
    if not len(P): return out, rows
    c, p, v = P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float); E = regions(c, p)
    if E is None: return out, rows
    a = peak_activity(E, [(c, p, v)]); g, e, d = E["g"], E["el"], E["d"]
    for mk in ("ac", "me3"):
        act = np.sqrt(a * rpm(mk, E["c"], E["s"], E["e"]))
        for dn, (fn, lim) in DN.items():
            w = act[e] * E["C"] * (d <= lim); S_ = np.bincount(g, w, nG); sh = w / np.where(S_[g] > 0, S_[g], 1); k = E["keep"] & (w > 0) & (sh >= .02) & OK[i][g]; m = np.zeros(nG, bool); m[g[k]] = True; o = np.load(f"{OB}/lists_peak_regions_{fn}.npz", allow_pickle=True)[f"{src}|{mk}"][i] & OK[i]; out[t, src, mk, dn] = m
            rows.append(dict(TF=t, binding=SN[src], activity=VN[mk], distance=dn, regions=len(a), regions_without_peak_strength=int((a == 0).sum()), links=int(k.sum()), linked_genes=int(m.sum()), linked_pct=100 * m.sum() / OK[i].sum(), linked_genes_with_reads=int(o.sum()), genes_gained=int((m & ~o).sum()), genes_lost=int((o & ~m).sum())))
    return out, rows
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 24)) as p: RS = p.map(job, [(t, s) for s in ("own", "std") for t in TFS], chunksize=1)
    L_ = {f"{s}|{v}|{d}": np.zeros((len(TFS), nG), bool) for s in ("own", "std") for v in VN for d in DN}
    for o, _ in RS:
        for (t, s, v, d), m in o.items(): L_[f"{s}|{v}|{d}"][TFS.index(t)] = m
    np.savez_compressed(f"{OB}/lists_peak_strength.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); D = pd.DataFrame([r for _, x in RS for r in x]); D.round(3).to_csv(f"{OB}/peak_strength_per_TF.tsv", sep="\t", index=False); assert (D.regions_without_peak_strength == 0).all(); PO = []
    for n, ts, v in (("77 TFs", TFS, "ac"), ("19 ChIP TFs", CT, "ac"), ("7 repressive TFs", REP, "me3")):
        for s in ("own", "std"):
            for d in DN: z = D[(D.binding == SN[s]) & (D.activity == VN[v]) & (D.distance == d) & D.TF.isin(ts) & (D.linked_genes > 0)]; PO.append(dict(TFs=n, binding=SN[s], activity=VN[v], distance=d, n_TFs=len(z), with_peak_strength=z.linked_genes.median(), smallest=z.linked_genes.min(), largest=z.linked_genes.max(), linked_pct=z.linked_pct.median(), with_reads=z.linked_genes_with_reads.median(), pairs=int(z.linked_genes.sum()), pairs_with_reads=int(z.linked_genes_with_reads.sum()), gained=int(z.genes_gained.sum()), lost=int(z.genes_lost.sum())))
    PO = pd.DataFrame(PO).round(1); PO.to_csv(f"{OB}/peak_strength_pooled.tsv", sep="\t", index=False); print("@@SIZES"); print(PO.to_csv(sep="|", index=False)); print("done")
