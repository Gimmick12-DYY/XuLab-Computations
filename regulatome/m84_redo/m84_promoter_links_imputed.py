# m84 (SPEC.md, "Added: how much of the own-peak links comes from promoter peaks"): imputed sites, link classes per TF and the sites themselves.
src_h = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_histone_build.py").read(); exec(src_h[:src_h.index("\ndef job(t):")]); DI = {"100 kb": 1e5, "500 kb": 5e5, "2 Mb": 2e6}; SN = {"imp": "imputed unmasked, current sites", "impstd": "imputed unmasked, p 1e-5 and q 1e-2"}
def job(t):
    f = f"{UW}/{t.lower()}/{VER['unmasked']}"
    if not os.path.exists(f): return t, [], {}
    i = TFS.index(t); m = sp.load_npz(f).tocsr(); r = np.diff(m.indptr).astype(np.int64); del m; n = int(r.sum()); rows, SI = [], {}; D = pd.read_csv(f"{OB}/imputed_sites/{t}.summits.tsv.gz", sep="\t"); K = D[(D.p > 5) & (D.q > 2)]; st = np.zeros(len(BC), bool); st[K.bin.values] = True
    for src, s in (("imp", MAP & (r >= int(CT_["unmasked|cutoff_cells"][t]))), ("impstd", MAP & st)):
        ix = np.flatnonzero(s); SI[src] = ix
        if not len(ix): continue
        E = bins_el(ix); q_ = E["d"] <= 2e6; g, e, d, C, kp = E["g"][q_], E["el"][q_], E["d"][q_], E["C"][q_], E["keep"][q_]; act = np.sqrt(r[ix] / n * 1e6 * rpm("ac", E["c"], E["s"], E["e"])); own = (E["s"][e] - 250 < TS[g]) & (E["e"][e] + 250 > TS[g])
        for dn, lim in DI.items():
            w = act[e] * C * (d <= lim); S = np.bincount(g, w, nG); sh = w / np.where(S[g] > 0, S[g], 1); k = np.flatnonzero(kp & (w > 0) & (sh >= .02) & OK[i][g]); a = np.zeros(nG, bool); b = a.copy(); a[g[k[own[k]]]] = True; b[g[k[~own[k]]]] = True; z = k[np.lexsort((d[k], -sh[k], g[k]))]; z = z[np.r_[True, g[z][1:] != g[z][:-1]]] if len(z) else z
            assert ((a | b) == (np.load(SV[dn], allow_pickle=True)[f"{src}|ac|{dn}"][i] & OK[i])).all(), (t, src, dn)
            rows.append(dict(TF=t, binding=SN[src], distance=dn, linked_genes=int((a | b).sum()), best_link_own_promoter=int(own[z].sum()), only_own_promoter=int((a & ~b).sum()), only_other_sites=int((b & ~a).sum()), both=int((a & b).sum())))
    print(t, flush=True); return t, rows, SI
SV = {"100 kb": f"{OB}/lists_peak_regions_imputed.npz", "2 Mb": f"{OB}/lists_peak_regions_imputed.npz", "500 kb": f"{OB}/lists_peak_regions_imputed_500kb.npz"}
if __name__ == "__main__":
    setup(); MK = {"ac": marks(FM["ac"])}
    with Pool(min(NC, 20)) as p: RS = p.map(job, TFS, chunksize=1)
    pd.DataFrame([q for x in RS for q in x[1]]).to_csv(f"{OB}/promoter_links_imputed.tsv", sep="\t", index=False); np.savez_compressed(f"{OB}/imputed_site_bins.npz", BC=BC, BS=BS, **{f"{s}|{t}": v for t, _, SI in RS for s, v in SI.items()}); print("lists equal the saved ones; done")
