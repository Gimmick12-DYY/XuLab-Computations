# m81 amendment 6 (SPEC.md): own reads + own peaks, gene scores from elements inside ATAC, low-accessibility elements, and moved low-accessibility elements.
s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_build.py").read(); exec(s0[:s0.index('if __name__ == "__main__":')])
U = pd.read_csv(f"{R}/../data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"]); ND = 10
def merge(s, e): o = np.argsort(s, kind="stable"); s, e = s[o].astype(np.int64), e[o].astype(np.int64); m = np.maximum.accumulate(e); i = np.flatnonzero(np.r_[True, s[1:] > m[:-1]]); return s[i], np.r_[m[i[1:] - 1], m[-1]]
UN = {ch: merge(U.s.values[U.c.values == ch], U.e.values[U.c.values == ch]) for ch in CHS}
def hit(M, c, s, e):
    r = np.zeros(len(c), bool)
    for ch in CHS:
        m = np.flatnonzero(c == ch)
        if len(m) and len(M[ch][0]): r[m] = np.searchsorted(M[ch][0], e[m], "left") > np.searchsorted(M[ch][1], s[m], "right")
    return r
def one(t):
    X, n = ends(f"{FR}/TF.{t}.bed.gz"); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; pc, ps = PC, PS
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; pc = np.r_[PC, P.c.values.astype(str)]; ps = np.r_[PS, (P.s + P.off).values - 250]
    mc, ms, me = [], [], []
    for ch in CHS: x = np.sort(np.maximum(ps[pc == ch], 0)); i = np.flatnonzero(np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]]); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    mc, ms, me = map(np.concatenate, (mc, ms, me)); g, e, d, h = pairs(mc, (ms + me) / 2); C = contact(g, d, h); slf = (ms[e] - 250 < TS[g]) & (me[e] + 250 > TS[g]); pe = np.zeros(len(mc), bool)
    for ch in CHS: m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right")
    kp = slf | ~pe[e]; rd = cnt(X, mc, ms, me); a = rd / n * 1e6; IN = hit(UN, mc, ms, me); N = a[e] * C; S = np.bincount(g, N, nG); Si = np.bincount(g, N * IN[e], nG); So = S - Si; So[So < 1e-9 * np.maximum(S, 1e-30)] = 0; LS = {}
    f5 = kp & (rd[e] >= 5); sh = N / np.where(S[g] > 0, S[g], 1); b = lambda k: np.bincount(g[k], minlength=nG) > 0; i_, o_ = f5 & IN[e] & (sh >= .02), f5 & ~IN[e] & (sh >= .02); LS["in_full"], LS["low_full"] = b(i_), b(o_); LS["in_within"] = b(f5 & IN[e] & (N >= .02 * Si[g]) & (Si[g] > 0)); LS["low_within"] = b(f5 & ~IN[e] & (N >= .02 * So[g]) & (So[g] > 0))
    Xin = sum(int((np.searchsorted(UN[ch][0], X[ch], "right") > np.searchsorted(UN[ch][1], X[ch], "right")).sum()) for ch in CHS); tot = sum(len(X[ch]) for ch in CHS); pk = ~pe
    q = dict(TF=t, reads=n, reads_outside_ATAC_pct=100 * (1 - Xin / max(tot, 1)), elements=len(mc), inside=int(IN.sum()), low=int((~IN).sum()), low_not_promoter=int((~IN & pk).sum()), inside_not_promoter=int((IN & pk).sum()), reads_in_inside=int(rd[IN].sum()), reads_in_low=int(rd[~IN].sum()), score_share_low_pct=100 * So.sum() / S.sum(), score_share_low_median_gene_pct=100 * np.median(So[S > 0] / S[S > 0]), links_inside=int(i_.sum()), links_low=int(o_.sum()), genes_inside=int(LS["in_full"].sum()), genes_low=int(LS["low_full"].sum()), genes_only_low=int((LS["low_full"] & ~LS["in_full"]).sum()), links_low_not_promoter=int((o_ & ~slf).sum()))
    # moved low-accessibility elements
    mv = np.flatnonzero(~IN & pk & (rd > 0)); rng = np.random.default_rng(20261214 + P79.index(t)); RN = np.zeros((ND, nG)); OWN = {ch: (ms[mc == ch], me[mc == ch]) for ch in CHS}; mid = (ms + me) / 2; w = (me - ms)[mv]; stay = ~IN & pe; base = np.bincount(g, N * stay[e], nG); sd = np.zeros(len(mv)); tall = {ch: np.sort(PS[PC == ch] + 250) for ch in CHS}; gc, gp = PC, PS + 250; left = 0
    for ch in CHS: k = np.flatnonzero(mc[mv] == ch); x = tall[ch]; m = mid[mv[k]]; i = np.clip(np.searchsorted(x, m), 1, len(x) - 1); i = np.where(np.abs(m - x[i - 1]) <= np.abs(m - x[i]), i - 1, i); sd[k] = m - x[i]
    for r in range(ND):
        nc = np.full(len(mv), "chr0", dtype=object); nm = np.zeros(len(mv)); todo = np.arange(len(mv))
        for _ in range(50):
            if not len(todo): break
            j = rng.integers(0, len(gc), len(todo)); c_ = gc[j]; m = gp[j] + sd[todo]; s_, e_ = (m - w[todo] / 2).astype(np.int64), (m + w[todo] / 2).astype(np.int64); ok = (s_ > 0) & (s_ < np.array([MX[c] for c in c_])) & ~hit(UN, c_, s_, e_) & ~hit(OWN, c_, s_, e_); near = np.zeros(len(todo), bool)
            for ch in CHS: k = np.flatnonzero(c_ == ch); x = tall[ch]; i = np.clip(np.searchsorted(x, m[k]), 1, len(x) - 1); near[k] = np.minimum(np.abs(m[k] - x[i - 1]), np.abs(m[k] - x[i])) >= np.abs(sd[todo][k]) - 1
            ok &= near; nc[todo[ok]] = c_[ok]; nm[todo[ok]] = m[ok]; todo = todo[~ok]
        left += len(todo); k = nc != "chr0"; RN[r] = base
        if k.any(): G_, E_, d_, h_ = pairs(nc[k].astype(str), nm[k]); RN[r] = base + np.bincount(G_, a[mv[k]][E_] * contact(G_, d_, h_), nG)
    q["moved"] = len(mv); q["not_placed_pct"] = 100 * left / max(ND * len(mv), 1); print(t, q["inside"], q["low"], q["not_placed_pct"], flush=True); return S, Si, So, RN, LS, q
if __name__ == "__main__":
    with Pool(min(NC, 6)) as p: HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32); [HIC.__setitem__(g, D) for g, D in p.imap(hic_rows, CHS)]
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01); del g, e, d, h; MX = {ch: int(en[c == ch].max()) for ch in CHS}
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250
    with Pool(NC) as p: RS = p.map(one, P79, chunksize=1)
    D0 = np.load(f"{OUT}/tf_abc.npz")["E-peak A-own|S"]; S = np.stack([r[0] for r in RS]); print("check: full score equals the first run, largest relative difference", np.nanmax(np.abs(S - D0) / np.where(D0 > 0, D0, 1)))
    np.savez_compressed(f"{OUT}/split_scores.npz", tfs=np.array(P79), full=S, inside=np.stack([r[1] for r in RS]), low=np.stack([r[2] for r in RS]), rand=np.stack([r[3] for r in RS]).astype(np.float32), **{f"L_{q}": np.stack([r[4][q] for r in RS]) for q in RS[0][4]}); pd.DataFrame([r[5] for r in RS]).to_csv(f"{OUT}/split_counts.tsv", sep="\t", index=False); print("done")
