# m84 (SPEC.md, "Added: overlap of the links with the Hi-C loops"). usage: facts | build | score
import sys; AV = sys.argv[:]; LO_W = AV[1]; LO_BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; LO_OUT = f"{LO_BD}/out/binding_histone"; LO_RP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; LO_P = f"{LO_OUT}/links_on_loops_distal_pairs.npz"
if LO_W != "score":
    sys.argv = ["x", "raw"]; s_ = open(f"{LO_BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1]); import gzip
    for t in ["CTCF", "MAZ", "SETDB1", "ZBTB7A", "ZIC2", "ZNF768", "ZNF777"]:
        f = f"{LO_BD}/out/chip_recall/{t}_recalled_peaks.narrowPeak"
        if t in GA_: GA_[t] = (GA_[t][0], f, "narrow", GA_[t][3])
        else: GB_[t] = ([f], GB_[t][1])
    OKG = np.asarray(OK).any(0); LP = "/work/users/d/y/dyy12/XuLab/hic/work_wt293t/loops/peakachu_{}.loops.0.7.bedpe"; KB = 10 ** 10
    def loops():
        X = []
        for r in (5000, 10000): d = pd.read_csv(LP.format(r), sep="\t", header=None, comment="#"); d = d[d[0] == d[3]].iloc[:, [0, 1, 2, 4, 5]]; d.columns = ["c", "s1", "e1", "s2", "e2"]; d["res"] = r; X.append(d)
        X = pd.concat(X, ignore_index=True); X["span"] = ((X.s2 + X.e2) - (X.s1 + X.e1)).abs() / 2; return X
    def partners(X, ext):  # for every tested gene: the other anchor of each loop that has the gene start in one anchor; merged per gene
        rw = []
        for ch in CHS:
            l = X[X.c == ch]; gi = np.flatnonzero((np.asarray(CH).astype(str) == ch) & OKG); gi = gi[np.argsort(TS[gi])]; x = TS[gi]
            for a, b, c, d in ((l.s1.values, l.e1.values, l.s2.values, l.e2.values), (l.s2.values, l.e2.values, l.s1.values, l.e1.values)):
                i, j = np.searchsorted(x, a - ext, "left"), np.searchsorted(x, b + ext, "left")
                for k in np.flatnonzero(j > i): rw += [(g, c[k] - ext, d[k] + ext, l.index[k]) for g in gi[i[k]:j[k]]]
        A = pd.DataFrame(rw, columns=["g", "s", "e", "loop"]).sort_values(["g", "s"]).reset_index(drop=True); ks, ke = A.g.values * KB + np.maximum(A.s.values, 0), A.g.values * KB + A.e.values; m = np.maximum.accumulate(ke); st = np.flatnonzero(np.r_[True, ks[1:] >= m[:-1]]); return A, ks[st], m[np.r_[st[1:] - 1, len(ks) - 1]]
    def on(P, g, s, e): i = np.searchsorted(P[0], g * KB + e, "left") - 1; return (i >= 0) & (P[1][np.maximum(i, 0)] > g * KB + np.maximum(s, 0))
    X = loops()
if LO_W == "facts":
    Y = X.copy(); print(f"@@L2 loops {len(X)} (5 kb calls {(X.res == 5000).sum()}, 10 kb calls {(X.res == 10000).sum()}) | median span {X.span.median():.0f} | smallest {X.span.min():.0f} | span at most 100 kb {(X.span <= 1e5).sum()} | at most 25 kb {(X.span <= 25000).sum()}")
    for ext in (0, 5000, 30000): A, _, _ = partners(X, ext); u = A.loop.unique(); print(f"@@L2 anchors +{ext}: loops with a tested gene start in an anchor {len(u)}, of these span at most 100 kb {(X.span[u] <= 1e5).sum()}, tested genes {A.g.nunique()} of {OKG.sum()}", flush=True)
    setup(); ch_ = np.asarray(CH).astype(str); print(f"@@L1 tested genes {OKG.sum()}, with the power law instead of Hi-C (weak own-promoter signal) {(BAD & OKG).sum()}")
    for D_ in (1000, 5000, 10000, 20000, 50000, 100000):
        gi = np.tile(np.flatnonzero(OKG), 2); n = len(gi) // 2; mid = np.r_[TS[gi[:n]] + D_, TS[gi[:n]] - D_].astype(float); y = np.flatnonzero(mid > 0); g, e, d, h = pairs(ch_[gi[y]], mid[y]); m = g == gi[y][e]; g, d, h = g[m], d[m], h[m]; c = contact(g, d, h); ps = np.minimum(plw(d, GAM, SCA), plw(RES, GAM, SCA, RES)); q = np.percentile(c, (10, 50, 90)); print(f"@@L1 {D_} bp | pairs {len(c)} | contact median {q[1]:.5f} | 10 to 90 % {q[0]:.5f} to {q[2]:.5f} = {q[2] / q[0]:.2f}-fold | added distance term {np.median(ps):.5f} = {100 * np.median(ps / c):.0f} % of the contact | no Hi-C value {100 * np.isnan(h).mean():.1f} %", flush=True)
elif LO_W == "build":
    def one(a):
        t, src = a; i = TFS.index(t)
        if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]
        else:
            f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None) if os.path.exists(f) and os.path.getsize(f) else None; P = P[P[8] >= -np.log10(.05)] if P is not None else None; S = [(P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float))] if P is not None and len(P) else None
        E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])) if S else None
        if E is None: return None
        a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e, d = E["g"][k], E["el"][k], E["d"][k]; w = np.sqrt(a * rpm("me3" if t in LO_RP else "ac", E["c"], E["s"], E["e"]))[e] * E["C"][k]; s = np.bincount(g, w, nG); q = E["keep"][k] & (w > 0) & OK[i][g]; h = q & (w >= .02 * s[g]); mx = np.zeros(len(a)); np.maximum.at(mx, e[h], w[h]); b = h & (w >= .5 * mx[e]); return np.c_[np.full(q.sum(), i), g[q], E["s"][e[q]], E["e"][e[q]], d[q], h[q], b[q]].astype(np.int64)
    def shuffled(a):  # gene kept, distance taken from another link of the same TF (same near / distal class), random side
        sd, G, D, W, ST, H = a; rng = np.random.default_rng(sd); o = np.lexsort((rng.random(len(G)), ST)); d2 = np.empty(len(G)); d2[H] = D[o]; mid = TS[G] + np.where(rng.random(len(G)) < .5, -1, 1) * d2; s, e = (mid - W / 2).astype(np.int64), (mid + W / 2).astype(np.int64); r = [on(P, G, s, e) for P in PP]; f = D > 20000; return [x[m].mean() for x in r for m in (slice(None), f)]
    def shuf(sd): return shuffled((sd, *ARG))
    setup(); MK = {m: marks(f) for m, f in FM.items()}; JB = [(t, "chip") for t in CT] + [(t, "own") for t in TFS]; PA = {x: partners(X, x) for x in (5000, 30000)}; PP = [PA[x][1:] for x in (5000, 30000)]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    out = {}; c19 = np.isin(TFS, CT)
    for (n, src, w19) in (("ChIP-seq 19", "chip", 1), ("ours 19", "own", 1), ("ours 77", "own", 0)):
        A = np.concatenate([r for (t, s), r in zip(JB, RS) if s == src and r is not None and (not w19 or t in CT)]); bins = np.minimum(A[:, 4] // 5000, 19)
        for k, rn in ((5, "every"), (6, "half")):
            L = A[A[:, k] == 1]; i, g, s, e, d = L[:, :5].T; f = d > 20000; ON = [on(P, g, s, e) for P in PP]; ST = i * 2 + f; H = np.lexsort((np.arange(len(g)), ST)); ARG = (g, d, e - s, ST, H)
            ref = np.load(f"{LO_OUT}/lists_best_gene_plus_half_as_strong_{'chip_recalled' if src == 'chip' else 'raw_q0.05'}.npz", allow_pickle=True)[rn]; M_ = np.zeros((len(TFS), nG), bool); M_[i, g] = True; assert (M_ == (ref & (c19[:, None] if w19 else True))).all(), (n, rn)
            with Pool(min(NC, 20)) as p: Q = np.array(p.map(shuf, range(20320000, 20321000), chunksize=10))
            N = A[A[:, 5] == 0]; nb = np.minimum(N[:, 4] // 5000, 19); lb = np.minimum(d // 5000, 19); ln = [f"@@L3 {n} | {rn} | links {len(g)} | distal {f.sum()} | TF-gene pairs {M_.sum()}"]
            for y, ext in enumerate((5000, 30000)):
                no = on(PP[y], N[:, 1], N[:, 2], N[:, 3])
                for z, m in enumerate((np.ones(len(g), bool), f)):
                    r = 100 * ON[y][m].mean(); q = 100 * Q[:, 2 * y + z]; wt = np.bincount(lb[m], minlength=20); cn = np.bincount(nb, minlength=20); hb = np.bincount(nb, no, 20); u = (cn > 0) & (wt > 0); un = 100 * (wt[u] * hb[u] / cn[u]).sum() / wt[u].sum(); ln.append(f"+{ext // 1000} kb {'distal' if z else 'all'}: on a loop {ON[y][m].sum()} = {r:.2f} % | random positions {q.mean():.2f} % | ratio {r / q.mean():.2f} ({r / np.percentile(q, 97.5):.2f} to {r / np.percentile(q, 2.5):.2f}) | own peaks not linked, same distance {un:.2f} %")
                B = np.zeros_like(M_); B[i[ON[y]], g[ON[y]]] = True; ln.append(f"+{ext // 1000} kb TF-gene pairs with a link on a loop {B.sum()} = {100 * B.sum() / M_.sum():.2f} %")
                if n != "ours 19" or True: near = np.zeros_like(M_); near[i[~f], g[~f]] = True; out[f"{n}|{rn}|{ext}|loop"] = M_ & ~near & B; out[f"{n}|{rn}|{ext}|none"] = M_ & ~near & ~B
            T_ = PA[5000][0]; T_ = T_[X.span.values[T_.loop.values] <= 1e5]; o = np.lexsort((s, g)); gs, ss, ee = g[o], s[o], e[o]; lo, hi = np.searchsorted(gs, T_.g.values, "left"), np.searchsorted(gs, T_.g.values, "right"); ht = np.array([bool(((ss[a:b] < y2) & (ee[a:b] > x1)).any()) for a, b, x1, y2 in zip(lo, hi, T_.s.values, T_.e.values)]); lh = pd.Series(ht).groupby(T_.loop.values).any(); ln.append(f"loops of at most 100 kb with a tested gene start {len(lh)}, with a link of any TF on them {lh.sum()} = {100 * lh.mean():.1f} %"); print("\n  ".join(ln), flush=True)
    np.savez_compressed(LO_P, tfs=np.array(TFS), genes=np.array(UG).astype(str), **out)
else:
    c_ = open(f"{LO_BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); LO_Z = np.load(LO_P, allow_pickle=True); assert (LO_Z["tfs"].astype(str) == np.array(TF)).all() and (LO_Z["genes"].astype(str) == M8["genes"].astype(str)).all(); T0 = T & OK
    for j, k in enumerate(x for x in LO_Z.files if "|" in x):
        n, rn, ext, w = k.split("|"); ID = np.flatnonzero(np.ones(len(TF), bool) if n.endswith("77") else u19); L = LO_Z[k] & OK; H, S, m = draws(L, ID, T0, 20330000 + 200 * j); q = np.asarray(S).sum(0); G, h = m.sum(), np.asarray(H).sum(); print(f"@@L4 {n} | {rn} | +{int(ext) // 1000} kb | {'with a link on a loop' if w == 'loop' else 'no link on a loop'} | pairs {G} | hits {h} | precision {100 * h / G:.2f} ({100 * q.mean() / G:.2f}) | ratio {h / q.mean():.2f} ({h / np.percentile(q, 97.5):.2f} to {h / max(np.percentile(q, 2.5), .5):.2f})", flush=True)
print("done")
