# m84 (SPEC.md, "Binding x histone marks"), step 1: links with sqrt(own reads x histone reads) as the activity; elements, Hi-C contact and code of m81_build.py. H3K27me3 versions are built when its tagAlign exists.
s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_build.py").read(); exec(s0[:s0.index('if __name__ == "__main__":')])
O = f"{R}/m84_redo/out/histone_variants"; os.makedirs(f"{O}/links", exist_ok=True); FAC, FME = f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", f"{O}/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"; ME = os.path.exists(FME)
def marks(f): K = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"], dtype={"c": "category"}); c = K.c.astype(str).values; return {ch: np.sort(K.s.values[c == ch]) for ch in CHS}, {ch: np.sort(K.e.values[c == ch]) for ch in CHS}, len(K)
def rpm(m, c, s, e):  # reads overlapping the element, per million
    A, B_, n = MK[m]; r = np.zeros(len(c))
    for ch in CHS: i = np.flatnonzero(c == ch); r[i] = np.searchsorted(A[ch], e[i], "left") - np.searchsorted(B_[ch], s[i], "right")
    return r / n * 1e6
def elements(t):
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; pc, ps = PC, PS; p0 = (np.array([], str), np.array([], np.int64))
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; p0 = (P.c.values.astype(str), (P.s + P.off).values.astype(np.int64)); pc = np.r_[PC, p0[0]]; ps = np.r_[PS, p0[1] - 250]
    mc, ms, me = [], [], []
    for ch in CHS:
        x = np.sort(np.maximum(ps[pc == ch], 0)); new = np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]] if len(x) else np.array([], bool); i = np.flatnonzero(new); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    mc, ms, me = map(np.concatenate, (mc, ms, me)); pe, pk = np.zeros(len(mc), bool), np.zeros(len(mc), bool)
    for ch in CHS:
        m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right"); y = np.sort(p0[1][p0[0] == ch]); pk[m] = np.searchsorted(y, me[m], "left") > np.searchsorted(y, ms[m], "left")
    return mc, ms, me, pe, pk
def build(t):
    X, n = ends(f"{FR}/TF.{t}.bed.gz"); c, st, en, pe, pk = elements(t); g, e, d, h = pairs(c, (st + en) / 2); C = contact(g, d, h); slf = (st[e] - 250 < TS[g]) & (en[e] + 250 > TS[g]); kp = slf | ~pe[e]; rd = cnt(X, c, st, en); a = rd / n * 1e6; K = {m: rpm(m, c, st, en) for m in MK}; A = {"own": a, "ac": np.sqrt(a * K["ac"])}
    if ME: A["me3"] = np.sqrt(a * K["me3"]); A["both"] = np.sqrt(a * (K["ac"] + SCALE * K["me3"]))
    q = dict(TF=t, elements=len(c), peak_elements=int(pk.sum()), elements_with_reads=int((rd > 0).sum())); LK = None
    for v, act in A.items():
        N = act[e] * C; S = np.bincount(g, N, nG); sh = N / np.where(S[g] > 0, S[g], 1); k = kp & (sh >= .02) & (rd[e] >= 5); np.savez_compressed(f"{O}/links/{t}.{v}.npz", gene=g[k], start=st[e[k]], end=en[e[k]], share=sh[k].astype(np.float32), reads=rd[e[k]], distance=d[k].astype(np.int32), self_promoter=slf[k], has_peak=pk[e[k]], **{f"rpm_{m}": x[e[k]].astype(np.float32) for m, x in K.items()}); LK = k if v == "own" else LK
        z = (rd > 0) & (act == 0); q.update({f"{v}|elements_dropped": int(z.sum()), f"{v}|own_links_dropped": int((LK & (act[e] == 0)).sum()), f"{v}|links": int(k.sum()), f"{v}|genes": len(np.unique(g[k]))})
    q["own_links_before"] = int(LK.sum())
    for m, x in K.items(): q[f"peaks_with_{m}_reads"] = int((pk & (x > 0)).sum()); q[f"peaks_median_{m}_rpm"] = float(np.median(x[pk])) if pk.any() else np.nan
    z = np.load(f"{R}/m81_tf_abc/out/links/{t}.E-peak.A-own.npz"); i = (z["reads"] >= 5) & (z["share"] >= .02); w = np.load(f"{O}/links/{t}.own.npz"); assert len(w["gene"]) == i.sum() and (w["gene"] == z["gene"][i]).all() and (w["start"] == z["start"][i]).all() and np.abs(w["share"] - z["share"][i]).max(initial=0) < 1e-5, t; print(t, flush=True); return q
if __name__ == "__main__":
    with Pool(min(NC, 6)) as p: HIC = np.full((nG, 2 * HW + 1), np.nan, np.float32); [HIC.__setitem__(g, D) for g, D in p.imap(hic_rows, CHS)]
    c, st, en = EL.chr.values.astype(str), EL.start.values, EL.end.values; g, e, d, h = pairs(c, (st + en) / 2); slf = (EL["class"].values[e] == "promoter") & (st[e] - 500 < TS[g]) & (en[e] + 500 > TS[g]); hs = np.zeros(nG); np.add.at(hs, g[slf], np.nan_to_num(h[slf])); has = np.zeros(nG, bool); has[g[slf]] = True; BAD = has & (hs < .01); del g, e, d, h
    k = np.isin(GA.chr.values.astype(str), CHS); PC = GA.chr.values.astype(str)[k]; PS = GA.tss.values[k].astype(np.int64) - 250; MK = {"ac": marks(FAC)}
    if ME: MK["me3"] = marks(FME)
    SCALE = 1.; print({m: x[2] for m, x in MK.items()}, "reads", flush=True)
    if ME:  # scale H3K27me3 so that both marks have the same total over the union of all TFs' elements
        with Pool(NC) as p: E_ = p.map(elements, P79, chunksize=1)
        uc, us, ue = [], [], []
        for ch in CHS: s = np.concatenate([x[1][x[0] == ch] for x in E_]); f = np.concatenate([x[2][x[0] == ch] for x in E_]); o = np.argsort(s, kind="stable"); s, f = s[o], f[o]; mx = np.maximum.accumulate(f); i = np.flatnonzero(np.r_[True, s[1:] > mx[:-1]]); uc.append(np.repeat(ch, len(i))); us.append(s[i]); ue.append(np.r_[mx[i[1:] - 1], mx[-1]])
        uc, us, ue = map(np.concatenate, (uc, us, ue)); ta, tm = rpm("ac", uc, us, ue).sum(), rpm("me3", uc, us, ue).sum(); SCALE = ta / tm; print(f"@@SCALE union elements {len(uc)}, H3K27ac {ta:.0f}, H3K27me3 {tm:.0f} reads per million, factor {SCALE:.4f}", flush=True)
    with Pool(NC) as p: Q = pd.DataFrame(p.map(build, P79, chunksize=1))
    Q["scale_me3"] = SCALE; Q.to_csv(f"{O}/build_counts.tsv", sep="\t", index=False); print("@@MEDIAN"); print(Q.median(numeric_only=True).round(2).to_string()); print("done")
