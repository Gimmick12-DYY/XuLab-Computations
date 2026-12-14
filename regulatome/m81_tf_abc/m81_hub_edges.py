# m81 amendment 8 (SPEC.md): do the ABC links support the coordinated-binding edges of the Figure 3 clusters and hubs?
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])  # UG, EL, Le, Lg, Ls, elem_of, V, TSSc, TSSp
O = f"{R}/m81_tf_abc/out"; C = f"{R}/../cobinding/results/ourrun_k50_clique_hubs_blacklist_removed"; P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; inp = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp = dict(zip(inp[0], inp[1])); n = len(UG); print("TFs with a clique file", len(inp))
if "CTCF" in inp and not os.path.exists(inp["CTCF"]): print("missing CTCF file")
def reg(v): q = pd.Series(list(v)).str.extract(r"^(.+):(\d+)-(\d+)$"); return q[0].values.astype(str), q[1].values.astype(np.int64), q[2].values.astype(np.int64)
def ov(a, b):  # which intervals of a touch any of b (b merged per chromosome)
    r = np.zeros(len(a[0]), bool)
    for ch in np.unique(b[0]):
        m = np.flatnonzero(a[0] == ch); k = b[0] == ch
        if not len(m): continue
        bs, be = b[1][k], b[2][k]; o = np.argsort(bs, kind="stable"); bs, be = bs[o], np.maximum.accumulate(be[o]); i = np.searchsorted(bs, a[2][m], "left"); r[m] = (i > 0) & (be[np.maximum(i - 1, 0)] > a[1][m])
    return r
EC, ES, EE = EL.chr.values.astype(str), EL.start.values.astype(np.int64), EL.end.values.astype(np.int64); cc = TSSc.astype(str); tp = TSSp.astype(np.int64); D = np.load(f"{O}/tf_abc.npz", allow_pickle=True); L1 = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool);
from scipy import sparse as sp; from multiprocessing import Pool
W0, W1 = 430000, 1950000; SE = (1248039, 1254347); PAN = "SOX4 NFYA MBD3 E4F1 ZNF507 MLX NME2 DR1 GLYR1 MTF2".split(); SETN = ["Own reads, own peaks", "Own reads, ATAC elements", "Current ABC links"]
def cur(t, a, pc, ps):
    b = np.zeros(len(EL), bool); e = elem_of(pc, ps) if len(pc) else np.array([], int); b[e[e >= 0]] = True; k = b[Le] & (Lg < n); g1, e1, p1 = Lg[k], Le[k], Ls[k].astype(bool); G2, Q2 = [], []
    for ch in np.unique(pc): j = np.flatnonzero(cc == ch); j = j[np.argsort(tp[j], kind="stable")]; m = np.flatnonzero(pc == ch); lo, hi = np.searchsorted(tp[j], ps[m] - 10000), np.searchsorted(tp[j], ps[m] + 10000, "right"); [(G2.extend(j[x:y]), Q2.extend([z] * (y - x))) for z, x, y in zip(m, lo, hi)]
    G2, Q2 = np.array(G2, int), np.array(Q2, int); s0 = set(zip(g1.tolist(), e1.tolist())); new = np.array([(u, v) not in s0 for u, v in zip(G2.tolist(), e[Q2].tolist())], bool) if len(G2) else np.zeros(0, bool); G2, Q2 = G2[new], Q2[new]; g = np.r_[g1, G2]; st_ = np.r_[ES[e1], ps[Q2] - 250]; en_ = np.r_[EE[e1], ps[Q2] + 250]; pr = np.r_[p1, np.zeros(len(G2), bool)]; ok = g < len(L1[a]); g, st_, en_, pr = g[ok], st_[ok], en_[ok], pr[ok]
    assert (np.bincount(g, minlength=n)[:n] > 0).__xor__(L1[a][:n]).sum() == 0, t
    return g, st_, en_, pr
FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; HD = f"{R}/m2c_abc_canonical/inputs/hic5kb_fixed"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); CHS = sorted(set(cc[:n])); CI = {c: i for i, c in enumerate(CHS)}; BIG = 400000000; NM = 10; DN = "dn" in sys.argv; FINE = DN or "reads" in sys.argv; BEST = str(np.load(f"{O}/eval_dn.npz", allow_pickle=True)["best"]) if "best" in sys.argv else "E-dn sub A-dn"; OWN = BEST.endswith("A-ownxdn"); SX = "_dnbest" if "best" in sys.argv else "_dn" if DN else "_reads" if FINE else ""; SETN = [f"Best denoised ({BEST})" if "best" in sys.argv else "Denoised ATAC, current rule", "Own reads x denoised ATAC", "Current ABC links"] if DN else SETN
GA = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "tss"]); GA = GA[GA.chr.isin(CHS)]; H = pd.read_csv(f"{C}/hub_regions.tsv", sep="\t"); HR = reg(H.hub_region); HTF = [set(t.split(",")) for t in H.tfs]
SEE = pd.read_csv(f"{R}/../paper_figures/figure3/source_data/se_hub_edges.tsv", sep="\t", dtype={"a": str, "b": str}); SEK = {(t,) + tuple(sorted((q.a, q.b))): k for k, q in enumerate(SEE.itertuples()) for t in q.tfs.split(",")}
def join(rc, rs, re_, ec, es, ee):  # all overlaps region x element
    A, B = [], []
    for ch in np.unique(rc):
        i = np.flatnonzero(rc == ch); j = np.flatnonzero(ec == ch)
        if not len(j): continue
        j = j[np.argsort(es[j], kind="stable")]; w = (ee[j] - es[j]).max(); lo, hi = np.searchsorted(es[j], rs[i] - w, "left"), np.searchsorted(es[j], re_[i], "left"); k = hi - lo; a = np.repeat(i, k); b = j[np.repeat(lo - np.r_[0, np.cumsum(k)[:-1]], k) + np.arange(k.sum())]; m = (es[b] < re_[a]) & (ee[b] > rs[a]); A.append(a[m]); B.append(b[m])
    return (np.concatenate(A), np.concatenate(B)) if A else (np.zeros(0, int), np.zeros(0, int))
def inc(a, b, shape): M = sp.csr_matrix((np.ones(len(a), np.int32), (a, b)), shape=shape); M.data[:] = 1; return M
def both(A, i, B, j):  # any common gene between row i of A and row j of B
    out = np.zeros(len(i), bool)
    for k in range(0, len(i), 200000): s_ = slice(k, k + 200000); out[s_] = np.asarray(A[i[s_]].multiply(B[j[s_]]).sum(1)).ravel() > 0
    return out
def one(t):
    a = P79.index(t); rng = np.random.default_rng(20261214 + a); X = pd.read_csv(inp2[t], header=None, sep="\t", usecols=[0])[0].astype(str).values; q = pd.read_csv(inp[t], sep="\t", usecols=["regions"]); cl = [str(x).split(";") for x in q.regions]; X = np.array(sorted(set(X) | {x for c in cl for x in c})); rc, rs, re_ = reg(X); k = np.isin(rc, CHS); X, rc, rs, re_ = X[k], rc[k], rs[k], re_[k]; N = len(X); ix = {x: i for i, x in enumerate(X)}; mid = (rs + re_) // 2; ci = np.array([CI[c] for c in rc]); gp = ci.astype(np.int64) * BIG + mid
    P = set()
    for c in cl:
        v = sorted(ix[x] for x in c if x in ix); P.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)) if rc[v[x]] == rc[v[y]])
    P = np.array(sorted(P), np.int64).reshape(-1, 2)
    if not len(P): return None
    key = np.sort(P[:, 0] * N + P[:, 1]); d = np.abs(gp[P[:, 0]] - gp[P[:, 1]])
    ra, rg = join(rc, rs, re_, cc[:n], tp[:n] - 250, tp[:n] + 250); PR = inc(ra, rg, (N, n)); isP = np.asarray(PR.sum(1)).ravel() > 0; x, _ = join(rc, rs, re_, GA.chr.values.astype(str), GA.tss.values.astype(np.int64) - 250, GA.tss.values.astype(np.int64) + 250); isQ = np.zeros(N, bool); isQ[x] = True; ty = np.where(isP, 0, np.where(isQ, 1, 2))
    F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); pos = np.where(F.st.values == "+", F.s.values, F.e.values - 1); fc = F.c.astype(str).values; rd = np.zeros(N, np.int64)
    for ch in CHS: m = rc == ch; z = np.sort(pos[fc == ch]); rd[m] = np.searchsorted(z, re_[m], "left") - np.searchsorted(z, rs[m], "left")
    del F, fc, pos; rb = np.searchsorted(np.quantile(rd, [1 / 3, 2 / 3]), rd, "right"); rf = np.searchsorted(np.unique(np.quantile(rd, [.1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98])), rd, "right"); hub = np.zeros(N, bool); own = np.array([t in x for x in HTF]) & (H.n_tfs.values >= 2); hub = ov((rc, rs, re_), tuple(x[own] for x in HR))
    node = np.where((rc == "chr19") & (rs < SE[1]) & (re_ > SE[0]), "SE", np.where((rc == "chr19") & (mid > W0) & (mid <= W1), (mid // 10000).astype(str), "")); se = np.array([SEK.get((t,) + tuple(sorted((node[i], node[j]))), -1) if node[i] and node[j] else -1 for i, j in P])
    keep = (d > 25000) | (se >= 0); P, d, se = P[keep], d[keep], se[keep]; nE = len(P)
    def match(strict):
        g_ = ty * 3 + rb if strict else ty * 20 + rf if FINE else ty * 3; pool = {v: (lambda o: o[np.argsort(gp[o], kind="stable")])(np.flatnonzero(g_ == v)) for v in np.unique(g_)}; out = np.full((nE, NM, 2), -1, np.int64); cnt_ = np.zeros(nE, int)
        for va in pool:
            for vb in pool:
                E1 = np.flatnonzero((g_[P[:, 0]] == va) & (g_[P[:, 1]] == vb)); A_, B_ = pool[va], pool[vb]; gA, gB = gp[A_], gp[B_]
                for _ in range(400 if FINE else 150):
                    E1 = E1[cnt_[E1] < NM]
                    if not len(E1): break
                    if strict: c0 = ci[P[E1, 0]].astype(np.int64) * BIG; lo, hi = np.searchsorted(gA, c0), np.searchsorted(gA, c0 + BIG); i = A_[lo + (rng.random(len(E1)) * (hi - lo)).astype(int)]
                    else: i = A_[rng.integers(0, len(A_), len(E1))]
                    sg = rng.choice([-1, 1], len(E1)); u, v = np.where(sg > 0, .9, 1.1), np.where(sg > 0, 1.1, .9); l, h_ = np.searchsorted(gB, gp[i] + sg * d[E1] * u, "left"), np.searchsorted(gB, gp[i] + sg * d[E1] * v, "right"); ok = h_ > l; e, i, l, h_ = E1[ok], i[ok], l[ok], h_[ok]; j = B_[l + (rng.random(len(e)) * (h_ - l)).astype(int)]; kk = np.minimum(i, j) * N + np.maximum(i, j); s_ = np.minimum(np.searchsorted(key, kk), len(key) - 1); ok = (key[s_] != kk) & (ci[i] == ci[j]) & (i != j); e, i, j = e[ok], i[ok], j[ok]; out[e, cnt_[e]] = np.c_[i, j]; cnt_[e] += 1
        return out, cnt_
    M1, M2 = match(False), match(True); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; pc, ps = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): z = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); z = z[z.q >= -np.log10(.05)]; pc, ps = z.c.values.astype(str), (z.s + z.off).values.astype(np.int64)
    S_ = np.zeros((3, 3, nE, 3), np.float32); pd1 = ((ty[P[:, 0]] == 0) & (ty[P[:, 1]] == 2)) | ((ty[P[:, 1]] == 0) & (ty[P[:, 0]] == 2)); lst = []
    for s_, nm in enumerate(SETN):
        if nm == SETN[2]: g, s1, e1, pr = cur(t, a, pc, ps) if len(pc) else (np.zeros(0, int),) * 4
        elif DN:
            z = np.load(f"{O}/links_dn/{t}.{BEST.replace(' ', '.') if s_ == 0 else 'E-dn.sub.A-ownxdn'}.npz"); g, s1, e1 = [z[x] for x in ("gene", "start", "end")]
            if s_ == 0 and len(pc) and not OWN:  # the Stage 1 rule: peaks within 10 kb of the TSS
                G2, Q2 = [], []
                for ch in np.unique(pc): j = np.flatnonzero(cc[:n] == ch); j = j[np.argsort(tp[j], kind="stable")]; m = np.flatnonzero(pc == ch); lo, hi = np.searchsorted(tp[j], ps[m] - 10000), np.searchsorted(tp[j], ps[m] + 10000, "right"); [(G2.extend(j[x:y]), Q2.extend([w] * (y - x))) for w, x, y in zip(m, lo, hi)]
                G2, Q2 = np.array(G2, int), np.array(Q2, int); g, s1, e1 = np.r_[g, G2], np.r_[s1, ps[Q2] - 250], np.r_[e1, ps[Q2] + 250]
        else: z = np.load(f"{O}/links/{t}.{'E-peak' if nm == SETN[0] else 'E-atac'}.A-own.npz"); k = z["reads"] >= 5; g, s1, e1 = [z[x][k] for x in ("gene", "start", "end")]
        if len(g): x, y = join(rc, rs, re_, cc[g], s1, e1); L = inc(x, g[y], (N, n))
        else: L = sp.csr_matrix((N, n), dtype=np.int32)
        hs = np.asarray(L.sum(1)).ravel() > 0
        def sup(i, j): return np.stack([np.where(ty[i] == 0, both(PR, i, L, j), both(PR, j, L, i)) & (np.minimum(ty[i], ty[j]) == 0) & (np.maximum(ty[i], ty[j]) == 2), both(L, i, L, j), hs[i] & hs[j]], 1)
        S_[s_, 0] = sup(P[:, 0], P[:, 1])
        for r_, (M, c_) in enumerate((M1, M2)): w = np.arange(NM)[None] < c_[:, None]; e, _ = np.nonzero(w); y = sup(*M[w].T); S_[s_, r_ + 1] = np.stack([np.bincount(e, y[:, v], nE) for v in range(3)], 1) / np.maximum(c_, 1)[:, None]
        for k in np.flatnonzero((se >= 0) & (S_[s_, 0, :, 0] > 0)):
            i, j = P[k] if ty[P[k][0]] == 0 else P[k][::-1]; gg = np.intersect1d(PR[i].indices, L[j].indices); lst.append(dict(link_set=nm, TF=t, edge=int(se[k]), distal_region=X[j], distal_label={SEE.a[se[k]]: SEE.label_a[se[k]], SEE.b[se[k]]: SEE.label_b[se[k]]}.get(node[j], node[j]), gene=",".join(UG[gg].astype(str)), kb=d[k] / 1e3, on_loop=int(SEE.on_loop[se[k]])))
    print(t, "regions", N, "edges", nE, "promoter-distal", int(pd1.sum()), "chr19 hub", int((se >= 0).sum()), "without a matched pair", int((M1[1] == 0).sum()), int((M2[1] == 0).sum()), flush=True); b5 = mid // 5000
    return dict(t=t, d=d, pd=pd1, h1=hub[P].any(1), h2=hub[P].all(1), se=se, c1=M1[1], c2=M2[1], S=S_, lst=lst, ch=ci[P[:, 0]], hb=b5[P], m1=np.where(M1[0][:, :3] >= 0, b5[M1[0][:, :3]], -1), m1c=ci[M1[0][:, :3, 0]], m2=np.where(M2[0][:, :3] >= 0, b5[M2[0][:, :3]], -1), m2c=ci[M2[0][:, :3, 0]], reads=rd[P].mean(1), rm1=(rd[M1[0]].mean(2) * (np.arange(NM)[None] < M1[1][:, None])).sum(1) / np.maximum(M1[1], 1), rm2=(rd[M2[0]].mean(2) * (np.arange(NM)[None] < M2[1][:, None])).sum(1) / np.maximum(M2[1], 1))
def hic(a):
    ch, x, y = a; Q = pd.read_csv(f"{HD}/{ch}/{ch}.KRobserved.gz", sep="\t", header=None); m = int(max(Q[1].max() // 5000, x.max(), y.max())) + 1; M = sp.csr_matrix((Q[2].fillna(0).values, (Q[0].values // 5000, Q[1].values // 5000)), shape=(m, m)); x, y = np.minimum(x, y), np.maximum(x, y); return np.concatenate([np.asarray(M[x[k:k + 500000], y[k:k + 500000]]).ravel() for k in range(0, len(x), 500000)])
inp2 = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp2 = dict(zip(inp2[0], inp2[2]))
if __name__ == "__main__":
    with Pool(NC) as p: RS = [r for r in p.imap_unordered(one, [t for t in P79 if t in inp and os.path.exists(inp[t])], chunksize=1) if r]
    RS.sort(key=lambda r: r["t"]); TN = [r["t"] for r in RS]; tf = np.repeat(np.arange(len(RS)), [len(r["d"]) for r in RS]); cat = lambda k: np.concatenate([r[k] for r in RS]); S = np.concatenate([r["S"] for r in RS], 2); PD, h1, h2, se, c1, c2 = map(cat, ("pd", "h1", "h2", "se", "c1", "c2")); ch, hb, m1, m1c, m2, m2c = map(cat, ("ch", "hb", "m1", "m1c", "m2", "m2c")); nE = len(tf)
    cx = np.r_[ch, m1c.ravel(), m2c.ravel()]; xx = np.r_[hb[:, 0], m1[..., 0].ravel(), m2[..., 0].ravel()]; yy = np.r_[hb[:, 1], m1[..., 1].ravel(), m2[..., 1].ravel()]; val = np.full(len(cx), np.nan); good = xx >= 0; J = [(c, np.flatnonzero(good & (cx == i))) for i, c in enumerate(CHS) if os.path.exists(f"{HD}/{c}/{c}.KRobserved.gz")]; J = [j for j in J if len(j[1])]
    with Pool(min(NC, 6)) as p: [val.__setitem__(j[1], v) for j, v in zip(J, p.imap(hic, [(c, xx[k], yy[k]) for c, k in J]))]
    HC = np.c_[val[:nE], np.nanmean(val[nE:4 * nE].reshape(nE, 3), 1), np.nanmean(val[4 * nE:].reshape(nE, 3), 1)]; np.savez_compressed(f"{O}/hub_edge_support{SX}.npz", tf=tf, TN=np.array(TN), S=S, PD=PD, h1=h1, h2=h2, se=se, c1=c1, c2=c2, HC=HC, dist=cat("d"))
    far = cat("d") > 25000; CLS = {"All edges": far, "Hub edges, one end or more": far & h1, "Hub edges, both ends": far & h2, "chr19 super-enhancer hub": se >= 0}; noT = ~np.isin(np.array(TN)[tf], ["ETS2", "RBBP4"]); CLS |= {"All edges, without ETS2 and RBBP4": far & noT, "Hub edges, without ETS2 and RBBP4": far & h1 & noT, "RBBP4": far & (np.array(TN)[tf] == "RBBP4"), "ETS2": far & (np.array(TN)[tf] == "ETS2")}
    rng = np.random.default_rng(20261214); BT = rng.multinomial(len(TN), np.ones(len(TN)) / len(TN), 2000); rows, per = [], []
    def ratio(y, z, w):
        a, b = np.bincount(tf[w], y[w], len(TN)), np.bincount(tf[w], z[w], len(TN)); q = (BT @ a) / np.maximum(BT @ b, 1e-9); q = q[np.isfinite(q) & (BT @ b > 0)]; return a.sum() / b.sum() if b.sum() else np.nan, *(np.percentile(q, [2.5, 97.5]) if len(q) and (a + b > 0).sum() > 1 else (np.nan, np.nan))
    for cn, m in CLS.items():
        for s_, nm in enumerate(SETN):
            for v, vn in enumerate(("S1", "S2", "S3")):
                g = m & PD if v == 0 else m; r = dict(edges=cn, link_set=nm, test=vn, n_edges=int(g.sum()), n_TFs=len(np.unique(tf[g])), supported=int(S[s_, 0, g, v].sum()), pct=100 * S[s_, 0, g, v].mean() if g.any() else np.nan)
                for k, c_ in ((1, c1), (2, c2)): w = g & (c_ > 0); rr = ratio(S[s_, 0, :, v], S[s_, k, :, v], w) if w.any() else (np.nan,) * 3; r |= {f"n_with_pairs_ref{k}": int(w.sum()), f"pct_same_edges_ref{k}": 100 * S[s_, 0, w, v].mean() if w.any() else np.nan, f"pct_matched_ref{k}": 100 * S[s_, k, w, v].mean() if w.any() else np.nan, f"ratio_ref{k}": rr[0], f"lo_ref{k}": rr[1], f"hi_ref{k}": rr[2]}
                w = g & (c2 > 0); q = []
                for i in np.unique(tf[w]):
                    u = w & (tf == i)
                    if u.sum() >= 20: q.append((S[s_, 0, u, v].mean() * 100, S[s_, 2, u, v].mean() * 100)); per.append(dict(edges=cn, link_set=nm, test=vn, TF=TN[i], n=int(u.sum()), pct=q[-1][0], pct_matched=q[-1][1])) if cn in list(CLS)[:3] else None
                if q: q = np.array(q); r |= dict(TFs_20=len(q), per_TF_min=q[:, 0].min(), per_TF_median=np.median(q[:, 0]), per_TF_max=q[:, 0].max(), matched_median=np.median(q[:, 1]), TFs_above=int((q[:, 0] > q[:, 1]).sum()))
                rows.append(r)
    T = pd.DataFrame(rows); HI = []
    for cn, m in CLS.items():
        for pn, g in (("all types", m), ("promoter-distal", m & PD)):
            r = dict(edges=cn, type=pn)
            for k in (1, 2): w = g & np.isfinite(HC[:, 0]) & np.isfinite(HC[:, k]); r |= {f"n{k}": int(w.sum()), f"contact_edges{k}": HC[w, 0].mean(), f"contact_matched{k}": HC[w, k].mean(), f"ratio{k}": HC[w, 0].mean() / HC[w, k].mean(), f"reads_edges{k}": cat("reads")[w].mean(), f"reads_matched{k}": cat(f"rm{k}")[w].mean()}
            HI.append(r)
    HI = pd.DataFrame(HI); u = np.unique(se[se >= 0]); z = []
    for s_, nm in enumerate(SETN): z.append(dict(link_set=nm, edges_drawn=len(SEE), found=len(u), promoter_distal=len(np.unique(se[(se >= 0) & PD])), **{f"edges with S{v + 1} by any of their TFs": len(np.unique(se[(se >= 0) & (S[s_, 0, :, v] > 0)])) for v in range(3)}))
    z = pd.DataFrame(z); LI = pd.DataFrame([x for r in RS for x in r["lst"]]).sort_values(["link_set", "gene", "kb"]); per = pd.DataFrame(per)
    with pd.ExcelWriter(f"{O}/tf_abc_hub_overlap.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w: T.to_excel(w, sheet_name=f"hub_edge_support{SX}", index=False); HI.to_excel(w, sheet_name=f"hub_edge_support{SX}", index=False, startrow=len(T) + 3); per.to_excel(w, sheet_name=f"hub_edge_support_per_TF{SX}", index=False); z.to_excel(w, sheet_name="hub_edge_chr19" + (SX if DN else ""), index=False); LI.to_excel(w, sheet_name="hub_edge_chr19" + (SX if DN else ""), index=False, startrow=len(z) + 3)
    pd.set_option("display.width", 350); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500); print(T[["edges", "link_set", "test", "n_edges", "n_TFs", "supported", "pct", "pct_matched_ref1", "ratio_ref1", "lo_ref1", "hi_ref1", "pct_matched_ref2", "ratio_ref2", "lo_ref2", "hi_ref2"]].round(3).to_string(index=False)); print(T[["edges", "link_set", "test", "TFs_20", "per_TF_min", "per_TF_median", "per_TF_max", "matched_median", "TFs_above", "n_with_pairs_ref1", "n_with_pairs_ref2", "pct_same_edges_ref2"]].round(2).to_string(index=False)); print(HI.round(4).to_string(index=False)); print(z.T.to_string()); print(LI.to_string(index=False)); print("done")
