# m84 (SPEC.md, "Added: the same for the imputed data"), step 2: all-links lists from the unmasked imputed calls, current sites and MACS2 sites at p < 1e-5 and q < 1e-2; binding only, x H3K27ac, x H3K27me3.
src_im = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_build.py").read(); exec(src_im[:src_im.index("def job(t):")]); src_hi = open(f"{R}/m84_redo/m84_histone_build.py").read(); exec(src_hi[src_hi.index("def marks(f):"):src_hi.index("def elements(t):")])
OB = f"{R}/m84_redo/out/binding_histone"; FM = {"ac": f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", "me3": f"{R}/m84_redo/out/histone_variants/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"}; CT_ = pd.read_csv(f"{OI}/counts_per_tf.tsv", sep="\t").set_index("TF"); SAVED = np.load(f"{OI}/lists_imputed_unmasked.npz", allow_pickle=True)["C"]
def job(t):
    f = f"{UW}/{t.lower()}/{VER['unmasked']}"
    if not os.path.exists(f): return t, {}, []
    i = TFS.index(t); m = sp.load_npz(f).tocsr(); r = np.diff(m.indptr).astype(np.int64); del m; n = int(r.sum()); o, rows = {}, []; D = pd.read_csv(f"{OB}/imputed_sites/{t}.summits.tsv.gz", sep="\t"); K = D[(D.p > 5) & (D.q > 2)]; st = np.zeros(len(BC), bool); st[K.bin.values] = True
    for src, s in (("imp", MAP & (r >= int(CT_["unmasked|cutoff_cells"][t]))), ("impstd", MAP & st)):
        ix = np.flatnonzero(s | PB); E = bins_el(ix); y = r[ix]; a = y / n * 1e6; ok = y >= 5; q = dict(TF=t, source=src, sites=int(s.sum()), median_cells_in_sites=float(np.median(r[s])) if s.any() else np.nan, elements=len(ix), elements_with_signal=int((y > 0).sum()), usable_elements=int(ok.sum())); L0 = None
        for v in ("only", "ac", "me3"):
            act = a if v == "only" else np.sqrt(a * rpm(v, E["c"], E["s"], E["e"])); w = act[E["el"]] * E["C"]; S = np.bincount(E["g"], w, nG); sh = w / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = E["keep"] & (sh >= .02) & ok[E["el"]]; M = np.zeros(nG, bool); M[E["g"][k]] = True; o[f"{src}|{v}"] = M & OK[i]; L0 = k if v == "only" else L0
            q.update({f"{v}|links": int(k.sum()), f"{v}|genes": int((M & OK[i]).sum()), f"{v}|elements_dropped": int(((a > 0) & (act == 0)).sum()), f"{v}|binding_only_links_dropped": int((L0 & (act[E["el"]] == 0)).sum())})
        if src == "imp": assert (o["imp|only"] == SAVED[i]).all(), t
        rows.append(q)
    print(t, flush=True); return t, o, rows
if __name__ == "__main__":
    setup(); off = {c: np.flatnonzero(BC == c)[0] for c in np.unique(BC)}; PB = np.zeros(len(BC), bool); PB[[off[c] + p // 1000 for c, p in zip(PC, PS + 250)]] = True; PB &= MAP; MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 10)) as p: RS = p.map(job, TFS, chunksize=1)
    L_ = {f"{s}|{v}": np.zeros((len(TFS), nG), bool) for s in ("imp", "impstd") for v in ("only", "ac", "me3")}
    for t, o, _ in RS:
        for k, M in o.items(): L_[k][TFS.index(t)] = M
    print("binding only with the current sites gives the saved lists"); np.savez_compressed(f"{OB}/lists_imputed_unmasked.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L_); Q = pd.DataFrame([q for x in RS for q in x[2]]); Q.to_csv(f"{OB}/counts_imputed_unmasked.tsv", sep="\t", index=False)
    for s, d in Q.groupby("source"): print("@@SITES", s, "TFs", len(d), "median", d.sites.median(), "min", d.sites.min(), "max", d.sites.max(), "under 100:", dict(d[d.sites < 100][["TF", "sites"]].values), "| usable elements median", d.usable_elements.median())
    print(Q.round(2).to_csv(sep="|", index=False)); print("done")
