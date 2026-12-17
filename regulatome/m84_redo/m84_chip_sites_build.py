# m84 (SPEC.md, "Our reads at the ChIP-seq sites"), step 1: share of reads of all 77 TFs in the ChIP-seq peaks of 19 TFs, and gene lists from the ChIP-seq sites with our reads or the reads of five other TFs as the activity.
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def lists(")]); from scipy.stats import hypergeom; OD = f"{R}/m84_redo/out/chip_sites"; os.makedirs(OD, exist_ok=True); Q10 = float(np.load(f"{R}/m84_redo/out/why_links/grid_chip.npz")["quantiles"][1]); MINR = 100000
def source(t): return ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow")
def union(fs):  # merged peak intervals of all files
    v = [intervals(f) for f in fs]; c, s, e = [np.concatenate([x[j] for x in v]) for j in range(3)]; C_, S_, E_ = [], [], []
    for ch in CHS:
        m = c == ch
        if not m.any(): continue
        o = np.argsort(s[m], kind="stable"); a, b = s[m][o].astype(np.int64), e[m][o].astype(np.int64); mx = np.maximum.accumulate(b); i = np.flatnonzero(np.r_[True, a[1:] > mx[:-1]]); C_.append(np.repeat(ch, len(i))); S_.append(a[i]); E_.append(np.r_[mx[i[1:] - 1], mx[-1]])
    return np.concatenate(C_), np.concatenate(S_), np.concatenate(E_)
def load(u):  # reads of one TF and its counts in the peaks of every ChIP TF
    X, n = ends(f"{FR}/TF.{u}.bed.gz"); return u, n, {t: cnt(X, *PKS[t]).astype(np.int32) for t in CT}
def listA(E, act, i):
    k = E["keep"] & (E["d"] <= 1e5) & (act[E["el"]] > 0); s = np.bincount(E["g"][k], act[E["el"][k]] * E["C"][k], nG); x = np.flatnonzero((s > 0) & OK[i]); rng = np.random.default_rng(SEED + i); M = np.zeros(nG, bool); M[x[np.lexsort((rng.random(len(x)), -s[x]))][:TOPN]] = True; return M
def listP(E, act, i, ok):
    w = act[E["el"]] * E["C"]; S = np.bincount(E["g"], w, nG); sh = w / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = E["keep"] & (sh >= .5) & (E["d"] <= 2e4) & ok[E["el"]] & (act[E["el"]] > 0); M = np.zeros(nG, bool); M[E["g"][k]] = True; return M & OK[i]
def job(t):
    i = TFS.index(t); fs, kd = source(t); S = [peaks(f, kd) for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = el(c, p); pa = peak_activity(E, S); pk = pa > 0; v = pa[pk]; ok = pa >= np.quantile(v, Q10); K = int((ok & pk).sum()); n0 = NRD[t]; o = {"chip|A": listA(E, pa, i), "chip|P": listP(E, pa, i, ok), "equal|A": listA(E, pk.astype(float), i)}; info = []
    def arm(nm, r):
        r = np.where(pk, r, 0); a = r.astype(float); rk = np.lexsort((np.random.default_rng([20268000, i]).random(len(r)), -r)); top = np.zeros(len(r), bool); top[rk[:K]] = True; o[f"{nm}|A"] = listA(E, a, i); o[f"{nm}|A5"] = listA(E, np.where(r >= 5, a, 0), i); o[f"{nm}|P"] = listP(E, a, i, top); o[f"{nm}|P10"] = listP(E, a, i, r >= 10); return dict(sites=int(pk.sum()), sites_with_a_read=int((r > 0).sum()), sites_5_reads=int((r >= 5).sum()), sites_10_reads=int((r >= 10).sum()), sites_kept_by_top_share=K, reads_at_sites=int(r.sum()))
    X, n = ends(f"{FR}/TF.{t}.bed.gz"); assert n == n0; info.append(dict(TF=t, arm="own", reads_from=t, reads=n, full_reads=n, **arm("own", cnt(X, E["c"], E["s"], E["e"]))))
    oth = [u for u in TFS if u != t]; up = sorted([u for u in oth if NRD[u] >= n0], key=lambda u: NRD[u]); dn = sorted([u for u in oth if NRD[u] < n0], key=lambda u: -NRD[u]); pick = (up + dn)[:5]
    for j, u in enumerate(pick):
        Y, m = ends(f"{FR}/TF.{u}.bed.gz")
        if m > n0:
            z = np.zeros(m, bool); tot = sum(len(Y[ch]) for ch in CHS); z = np.zeros(tot, bool); z[np.random.default_rng([20268100 + j, i]).choice(tot, min(n0, tot), replace=False)] = True; off = np.cumsum([0] + [len(Y[ch]) for ch in CHS]); Y = {ch: Y[ch][z[off[q]:off[q + 1]]] for q, ch in enumerate(CHS)}
        info.append(dict(TF=t, arm=f"other{j}", reads_from=u, reads=min(m, n0), full_reads=m, **arm(f"other{j}", cnt(Y, E["c"], E["s"], E["e"]))))
    print(t, pick, flush=True); return t, o, info
if __name__ == "__main__":
    setup(); PKS = {t: union(source(t)[0]) for t in CT}
    with Pool(min(NC, 8)) as p: RD = p.map(load, TFS, chunksize=1)
    NRD = {u: n for u, n, _ in RD}; rows, full = [], []
    for t in CT:
        tot = {u: int(c[t].sum()) for u, n, c in RD}; sh = {u: 100 * tot[u] / NRD[u] for u in TFS}; ot = [u for u in TFS if u != t]; big = [u for u in ot if NRD[u] >= MINR]; a = np.array([sh[u] for u in ot]); b = np.array([sh[u] for u in big]); k = {u: c[t] for u, n, c in RD}; cov = lambda u, m: 100 * (hypergeom.sf(4, NRD[u], k[u], m).mean() if m < NRD[u] else (k[u] >= 5).mean())
        deep = [u for u in ot if NRD[u] >= NRD[t]]; cd = np.array([cov(u, NRD[t]) for u in deep]); own = cov(t, NRD[t]); pr = np.array([(cov(t, min(NRD[t], NRD[u])), cov(u, min(NRD[t], NRD[u]))) for u in big])
        rows.append(dict(TF=t, reads=NRD[t], peaks=len(PKS[t][0]), peak_Mb=(PKS[t][2] - PKS[t][1]).sum() / 1e6, reads_in_peaks=tot[t], own_share_pct=sh[t], others_median_pct=np.median(a), others_low=a.min(), others_high=a.max(), own_over_median=sh[t] / np.median(a), rank_of_77=1 + int((a > sh[t]).sum()), rank_among_100k_reads=1 + int((b > sh[t]).sum()), TFs_with_100k_reads=len(big) + 1, best_other=ot[int(a.argmax())], covered_own_pct=own, deeper_TFs=len(deep), covered_others_median_pct=np.median(cd) if len(cd) else np.nan, covered_ratio=own / np.median(cd) if len(cd) and np.median(cd) > 0 else np.nan, covered_rank=1 + int((cd > own).sum()), pairs=len(pr), pairs_own_higher=int((pr[:, 0] > pr[:, 1]).sum()), pairs_other_higher=int((pr[:, 0] < pr[:, 1]).sum())))
        full += [dict(ChIP_TF=t, reads_of=u, reads=NRD[u], share_pct=sh[u], own=u == t) for u in TFS]
    S1 = pd.DataFrame(rows); S1.to_csv(f"{OD}/site_level.tsv", sep="\t", index=False); pd.DataFrame(full).to_csv(f"{OD}/site_level_all_pairs.tsv", sep="\t", index=False); del RD
    with Pool(min(NC, 6)) as p: RS = p.map(job, CT, chunksize=1)
    o = {k: np.zeros((len(TFS), nG), bool) for k in RS[0][1]}
    for t, m, _ in RS:
        for k in m: o[k][TFS.index(t)] = m[k]
    zA = np.load(f"{R}/m84_redo/out/list_rule_A_strength_top1000/chip_seq_lists.npz", allow_pickle=True)["M"]; zP = np.load(f"{R}/m84_redo/out/why_links/chosen_lists.npz", allow_pickle=True)["chip"]; assert (o["chip|A"] == zA).all() and (o["chip|P"] == zP).all(); print("@@CHECK ChIP-seq arm equals the earlier lists, both rules")
    np.savez_compressed(f"{OD}/lists.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **o); pd.DataFrame([x for r in RS for x in r[2]]).to_csv(f"{OD}/arms.tsv", sep="\t", index=False); print("done")
