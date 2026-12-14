# m81 amendment 4 (SPEC.md): links and gene scores with background-free ATAC signal as activity. Contact and share code from m81_build.py.
s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_build.py").read(); exec(s0[:s0.index('if __name__ == "__main__":')])
W = f"{OUT}/dn"; BLK = f"{R}/m2_abc/abc_v1.1.2/reference/hg38/GRCh38_unified_blacklist.bed"; U3 = f"{R}/../data/HEK293T_ATAC_union3.bed.gz"
def bed(f): d = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"], comment="#"); return {ch: merge(*[x[d.c.values == ch] for x in (d.s.values, d.e.values)]) for ch in CHS}
def merge(s, e, gap=0):
    o = np.argsort(s, kind="stable"); s, e = s[o].astype(np.int64), e[o].astype(np.int64)
    if not len(s): return s, e
    m = np.maximum.accumulate(e); i = np.flatnonzero(np.r_[True, s[1:] > m[:-1] + gap]); return s[i], np.r_[m[i[1:] - 1], m[-1]]
def hit(M, c, s, e):  # interval overlaps a merged set
    r = np.zeros(len(c), bool)
    for ch in CHS: m = np.flatnonzero(c == ch); a, b = M[ch]; r[m] = np.searchsorted(a, e[m], "left") > np.searchsorted(b, s[m], "right")
    return r
def track(f):
    d = pd.read_csv(f, sep="\t", header=None, names=["c", "s", "e", "v"], dtype={"c": "category", "s": np.int32, "e": np.int32, "v": np.float32}); cc = d.c.astype(str).values; T_ = {}
    for ch in CHS:
        m = cc == ch; s, e, v = d.s.values[m].astype(np.int64), d.e.values[m].astype(np.int64), d.v.values[m].astype(float); a, b = BL[ch]; v[np.searchsorted(a, e, "left") > np.searchsorted(b, s, "right")] = 0; k = v > 0; s, e, v = s[k], e[k], v[k]; T_[ch] = (s, e, v, np.r_[0, np.cumsum((e - s) * v)])
    return T_
def integ(T_, c, s, e):  # signal summed over [s, e) / 150
    r = np.zeros(len(c))
    for ch in CHS:
        m = np.flatnonzero(c == ch); S_, E_, v, cu = T_[ch]
        def I(x): i = np.searchsorted(S_, x, "right") - 1; j = np.maximum(i, 0); return np.where(i < 0, 0, cu[j] + v[j] * (np.minimum(x, E_[j]) - S_[j]))
        if len(S_): r[m] = I(e[m]) - I(s[m])
    return np.maximum(r, 0) / 150
def one(t):
    X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = {}; f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c5, p5 = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; c5, p5 = P.c.values.astype(str), (P.s + P.off).values.astype(np.int64)
    q = dict(TF=t, reads=n, peaks=len(c5)); q["in_called_ATAC_peaks"] = int(hit(UN, c5, p5, p5 + 1).sum()); q["in_current_elements"] = int((elem_of(c5, p5) >= 0).sum()) if len(c5) else 0; w10 = window(c5, p5, 10000) if len(c5) else np.zeros(nG, bool)
    for el, (c, st, en, (g, e, d, C, slf, kp)) in ELS.items():
        rd = cnt(X, c, st, en); a = rd / n * 1e6; pk = np.zeros(len(c), bool)
        for ch in np.unique(c5):
            if ch not in CHS: continue
            m = np.flatnonzero(c == ch); p = p5[c5 == ch]; i = np.searchsorted(st[m], p, "right") - 1; ok = i >= 0; i, p = i[ok], p[ok]; ok = p < en[m[i]]; pk[m[i[ok]]] = True; q[f"in_{el}"] = q.get(f"in_{el}", 0) + int(ok.sum())
        pe, re_ = pk[e], rd[e]
        for tr in TRK:
            for an in ("A-dn", "A-dnK27", "A-ownxdn"):
                v = f"{el} {tr} {an}"
                if an == "A-ownxdn": N = np.sqrt(a * ACT[el, tr])[e] * C; S = np.bincount(g, N, nG); sh = N / np.where(S[g] > 0, S[g], 1); rules = (re_ >= 2, re_ >= 5, re_ >= 10); GS = S; pr = np.bincount(g, N * slf, nG)
                else: sh = SH[v]; rules = (pe, re_ >= 5, re_ >= 10); k = pe & kp; GS = np.bincount(g[k], sh[k], nG); k &= slf; pr = np.bincount(g[k], sh[k], nG)
                LS = np.zeros((3, 3, nG), bool); nl = np.zeros((3, 3), int)
                for i, th in enumerate((.01, .02, .05)):
                    y = kp & (sh >= th)
                    for b, u in enumerate(rules): k = y & u; LS[i, b, g[k]] = True; nl[i, b] = k.sum()
                    if i == 1: k = y & rules[1 if an == "A-ownxdn" else 0]
                    if i == 1: ds = np.histogram(d[k], [0, 1e3, 1e4, 5e4, 2e5, 1e6, 5e6])[0]; n02 = np.bincount(g[k], minlength=nG); np.savez_compressed(f"{OUT}/links_dn/{t}.{v.replace(' ', '.')}.npz", gene=g[k], start=st[e[k]], end=en[e[k]], share=sh[k].astype(np.float32), reads=re_[k], distance=d[k].astype(np.int32), self_promoter=slf[k], called_atac=INU[el][e[k]])
                r[v] = dict(S=GS, Sprom=pr, n02=n02, LS=LS, nl=nl, dist=ds)
    print(t, flush=True); return r, q, w10
if __name__ == "__main__":
    os.makedirs(f"{OUT}/links_dn", exist_ok=True); BL, UN = bed(BLK), bed(U3); TRK = {"sub": track(f"{W}/dn_sub.bdg"), "fe": track(f"{W}/dn_fe.bdg")}; print("tracks read", flush=True)
    with Pool(min(NC, 6)) as p: HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32); [HIC.__setitem__(g, D) for g, D in p.imap(hic_rows, CHS)]
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01); del g, e, d, h
    KK = pd.read_csv(f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"], dtype={"c": "category"}); KN = len(KK); kc = KK.c.astype(str).values; KS = {ch: np.sort(KK.s.values[kc == ch]) for ch in CHS}; KE = {ch: np.sort(KK.e.values[kc == ch]) for ch in CHS}; del KK, kc
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250; ELS, CT = {}, []
    mc, ms, me, pe = [], [], [], []
    for ch in CHS:
        s, e, _, _ = TRK["sub"][ch]; s, e = merge(s, e, 200); m = e - s >= 150; x = np.maximum(PS[PC == ch], 0); s, e = merge(np.r_[s[m], x], np.r_[e[m], x + 500]); x = np.sort(x); mc.append(np.repeat(ch, len(s))); ms.append(s); me.append(e); pe.append(np.searchsorted(x, e, "left") > np.searchsorted(x + 500, s, "right"))
    bc, bs = [], []
    for ch in CHS: n = int(TRK["sub"][ch][1].max() // RES) + 1; bc.append(np.repeat(ch, n)); bs.append(np.arange(n) * RES)
    bc, bs = np.concatenate(bc), np.concatenate(bs); m = integ(TRK["sub"], bc, bs, bs + RES) > 0; bc, bs = bc[m], bs[m]; SETS = {"E-dn": (*map(np.concatenate, (mc, ms, me)), np.concatenate(pe)), "E-dnbin": (bc, bs, bs + RES, None)}; ACT, SH, INU = {}, {}, {}
    cur = {ch: merge(st[c == ch], en[c == ch]) for ch in CHS}
    for el, (c_, s_, e_, pr) in SETS.items():
        g, e, d, h = pairs(c_, (s_ + e_) / 2); C = contact(g, d, h); del h; slf = (s_[e] - 250 < TS[g]) & (e_[e] + 250 > TS[g]) if pr is not None else s_[e] == TS[g] // RES * RES; kp = slf | ~pr[e] if pr is not None else np.ones(len(g), bool); ELS[el] = (c_, s_, e_, (g, e, d, C, slf, kp)); INU[el] = hit(UN, c_, s_, e_); K = k27(c_, s_, e_); ic = hit(cur, c_, s_, e_)
        for tr in TRK:
            A = integ(TRK[tr], c_, s_, e_); ACT[el, tr] = A; per = np.bincount(g, A[e] > 0, nG)
            for an, act in (("A-dn", A), ("A-dnK27", np.sqrt(A * K))): N = act[e] * C; S = np.bincount(g, N, nG); SH[f"{el} {tr} {an}"] = (N / np.where(S[g] > 0, S[g], 1)).astype(np.float32)
            y = SH[f"{el} {tr} A-dn"] >= .02; CT.append(dict(elements=el, track=tr, n_elements=len(c_), Mb=(e_ - s_).sum() / 1e6, n_in_called_peaks=int(INU[el].sum()), n_outside=int((~INU[el]).sum()), activity_in_pct=100 * A[INU[el]].sum() / A.sum(), activity_outside_pct=100 * A[~INU[el]].sum() / A.sum(), n_in_current_elements=int(ic.sum()), median_width=np.median(e_ - s_), elements_within_5Mb_per_gene=np.median(per), elements_share_02_per_gene=np.median(np.bincount(g[y], minlength=nG)), share_02_links_outside_pct=100 * np.mean(~INU[el][e[y]])))
        print(el, len(c_), "pairs", len(g), flush=True)
    tot = {tr: sum(x[3][-1] for x in TRK[tr].values()) / 150 for tr in TRK}; uc = np.concatenate([np.repeat(ch, len(UN[ch][0])) for ch in CHS]); us, ue = [np.concatenate([UN[ch][i] for ch in CHS]) for i in (0, 1)]
    for tr in TRK: CT.append(dict(elements="called ATAC peaks (union3)", track=tr, n_elements=len(uc), Mb=(ue - us).sum() / 1e6, activity_in_pct=100 * integ(TRK[tr], uc, us, ue).sum() / tot[tr])); CT.append(dict(elements="current ABC elements", track=tr, n_elements=len(c), Mb=(en - st).sum() / 1e6, activity_in_pct=100 * integ(TRK[tr], c, st, en).sum() / tot[tr]))
    CT = pd.DataFrame(CT); print(CT.round(2).T.to_string()); CT.to_csv(f"{OUT}/dn_element_counts.tsv", sep="\t", index=False)
    with Pool(min(NC, 6)) as p: RS = p.map(one, P79, chunksize=1)
    Q = pd.DataFrame([x[1] for x in RS]).fillna(0); OD = {"tfs": np.array(P79), "genes": UG, "W10": np.stack([x[2] for x in RS])}
    for v in RS[0][0]:
        for q in RS[0][0][v]: OD[f"{v}|{q}"] = np.stack([x[0][v][q] for x in RS])
        Q[f"genes {v}"] = OD[f"{v}|LS"][:, 1, 0].sum(1)
    Q["genes current links"] = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool).sum(1); Q.to_csv(f"{OUT}/dn_per_tf_counts.tsv", sep="\t", index=False); print(Q.sum(numeric_only=True).to_string()); print(Q.median(numeric_only=True).to_string()); np.savez_compressed(f"{OUT}/tf_abc_dn.npz", **OD); print("done")
