# m84 (SPEC.md, "Added: P2"): published ABC activity over candidate elements and the peaks of the TF; links only through elements with a peak.
src_o = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_original_abc_build.py").read(); exec(src_o[:src_o.index("def act_(a_):")]); FM = {"ac": FM["ac"], "atac": f"{R}/m2_abc/inputs/omniatac_merged.tn5.tagAlign.gz"}
def one(a_):
    t, src = a_; i = TFS.index(t) if t else None; pc, ps, pe = peaks_of(t, src) if t else (np.array([], str), np.array([], np.int64), np.array([], np.int64)); h = np.isin(pc, CHS); pc, ps, pe = pc[h], ps[h], pe[h]
    c, s, e, pr = union(pc, ps, pe); n = len(c); cand, peak, same = np.zeros(n, bool), np.zeros(n, bool), np.full(n, -1)
    for ch in CHS:
        m = np.flatnonzero(c == ch)
        for o, q0, q1 in ((cand, es[ec == ch], ee[ec == ch]), (peak, ps[pc == ch], pe[pc == ch])):
            if len(q0): o[m] = np.searchsorted(np.sort(q0), e[m], "left") > np.searchsorted(np.sort(q1), s[m], "right")
        k = np.flatnonzero(ec == ch); k = k[np.argsort(es[k])]; j = np.clip(np.searchsorted(es[k], s[m]), 0, len(k) - 1); hit = (es[k[j]] == s[m]) & (ee[k[j]] == e[m]); same[m[hit]] = k[j[hit]]
    a = np.zeros(n); a[same >= 0] = A0[same[same >= 0]]; w = np.flatnonzero(same < 0)
    if len(w):
        v = np.ones(len(w))
        for m in ("atac", "ac"):
            x = rpm(m, c[w], s[w], e[w]); y = np.zeros(len(w))
            for p in (False, True): z = pr[w] == p; y[z] = np.interp(x[z], *QM[m, p])
            v *= y
        a[w] = np.sqrt(v)
    g, j, d, C, sl, kp = frame(c, s, e, pr); wt = a[j] * C; S = np.bincount(g, wt, nG); sh = np.where(sl, 1., wt / S[g]); ok = kp & (sh >= .02)
    if not t: return ok.sum(), g[ok].astype(np.int64) * len(EL) + same[j[ok]]
    k = ok & peak[j]; m = np.zeros(nG, bool); m[g[k]] = True; m &= OK[i]; new = ~cand; on = np.zeros(nG, bool); on[g[k & cand[j]]] = True; L1 = np.zeros(nG, bool); L1[g[k & new[j]]] = True; L1 &= OK[i]; best = np.zeros(n); np.maximum.at(best, j[kp], sh[kp])
    print(t, src, n, flush=True); return t, src, m, dict(TF=t, source=f"{src}P2", elements=n, elements_with_signal=int(peak.sum()), **{"P|links": int(k.sum()), "P|genes": int(m.sum()), "P|elements_dropped": 0, "P|binding_only_links_dropped": 0}), dict(TF=t, peaks_from={"chip": "ChIP-seq", "own": "ours, q 0.05", "std": "ours, p 1e-5 and q 1e-2"}[src], sites_with_a_peak=int(peak.sum()), on_ATAC_sites=int((peak & cand).sum()), low_accessibility_sites=int(new.sum()), low_accessibility_sites_at_0_02=int((best[new] >= .02).sum()), activity_median_low_accessibility=float(np.median(a[new])) if new.any() else np.nan, activity_median_ATAC_sites=float(np.median(a[peak & cand])) if (peak & cand).any() else np.nan, linked_genes=int(m.sum()), genes_with_a_low_accessibility_link=int(L1.sum()), genes_only_low_accessibility=int((L1 & ~on).sum()))
if __name__ == "__main__":
    setup(); assert len(EL) == 142706; E2 = pd.read_csv(f"{NB}/Neighborhoods/EnhancerList.txt", sep="\t"); print([c for c in E2.columns if "norm" in c.lower() or "RPM" in c or "activity" in c]); NA = {"ac": "normalized_h3K27ac", "atac": next(c for c in E2.columns if c.lower() in ("normalized_atac", "normalized_atac_enh"))}
    ec, es, ee = EL.chr.values.astype(str), EL.start.values, EL.end.values; A0 = EL.activity_base.values; pr0 = EL["class"].values == "promoter"; q = np.sqrt(E2[NA["ac"]].values * E2[NA["atac"]].values); print("published activity against the square root of both columns, largest relative difference", np.nanmax(np.abs(q - A0) / np.maximum(A0, 1e-6))); assert np.allclose(q, A0, rtol=1e-3, atol=1e-3)
    with Pool(2) as p: MK = dict(zip(FM, p.map(marks, FM.values())))
    QM = {}
    for m in FM:
        x = rpm(m, ec, es, ee); y = E2[NA[m]].values
        for p in (False, True): z = pr0 == p; QM[m, p] = (np.sort(x[z]), np.sort(y[z])); print(m, "promoters" if p else "others", "mapped against published, correlation", round(np.corrcoef(np.interp(x[z], *QM[m, p]), y[z])[0, 1], 4), flush=True)
    n0, k0 = one(("", "")); assert n0 == len(Lg) and set(k0.tolist()) == set((Lg.astype(np.int64) * len(EL) + Le).tolist()); print("without peaks: the published links", n0, flush=True)
    with Pool(min(NC, 16)) as p: RS = p.map(one, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std") for t in TFS], chunksize=1)
    L_ = {f"{s}P2|P": np.zeros((len(TFS), nG), bool) for s in ("chip", "own", "std")}
    for t, s, m, _, _ in RS: L_[f"{s}P2|P"][TFS.index(t)] = m
    np.savez_compressed(f"{OB}/lists_original_abc_P2.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); pd.DataFrame([x[3] for x in RS]).to_csv(f"{OB}/counts_original_abc_P2.tsv", sep="\t", index=False); D = pd.DataFrame([x[4] for x in RS]); D.to_csv(f"{OB}/low_accessibility_sites_P2.tsv", sep="\t", index=False); P0 = np.load(f"{OB}/lists_original_abc.npz", allow_pickle=True); print("@@LOWACC")
    for n, k, s, ts in (("19 ChIP TFs", "ChIP-seq", "chip", CT), *((g, k, s, ts) for g, ts in (("19 ChIP TFs", CT), ("77 TFs", TFS)) for k, s in (("ours, q 0.05", "own"), ("ours, p 1e-5 and q 1e-2", "std")))):
        z = D[(D.peaks_from == k) & D.TF.isin(ts) & (D.sites_with_a_peak > 0)]; f = lambda c: f"{z[c].median():.4g} ({z[c].min():.4g}-{z[c].max():.4g}), sum {z[c].sum():.0f}"; I_ = [TFS.index(t) for t in ts]; a, b = L_[f"{s}P2|P"][I_], P0[f"{s}P|P"][I_]; print(f"{n}|{k}|TFs {len(z)}|" + "|".join(f"{c} {f(c)}" for c in D.columns[2:]) + f"|against P: gained {(a & ~b).sum()}, lost {(b & ~a).sum()}")
    print("@@CHIPTF"); print(D[D.TF.isin(CT)].drop(columns=["on_ATAC_sites"]).round(2).to_csv(sep="|", index=False)); W = pd.read_csv(f"{OB}/share_check_original_abc.tsv", sep="\t"); W["pct"] = 100 * W.linked_genes / W.tested; print("@@TPCT"); print(W.groupby(["source", "added_peaks", "version"]).pct.agg(["count", "median", "min", "max"]).round(2).to_csv(sep="|")); print("done")
