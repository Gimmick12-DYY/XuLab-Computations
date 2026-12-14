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
FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; HD = f"{R}/m2c_abc_canonical/inputs/hic5kb_fixed"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); CHS = sorted(set(cc[:n])); CI = {c: i for i, c in enumerate(CHS)}; BIG = 400000000; NM = 30; DN = "dn" in sys.argv; FINE = DN or "reads" in sys.argv; BEST = str(np.load(f"{O}/eval_dn.npz", allow_pickle=True)["best"]) if "best" in sys.argv else "E-dn sub A-dn"; OWN = BEST.endswith("A-ownxdn"); SX = "_dnbest" if "best" in sys.argv else "_dn" if DN else "_reads" if FINE else ""; SETN = [f"Best denoised ({BEST})" if "best" in sys.argv else "Denoised ATAC, current rule", "Own reads x denoised ATAC", "Current ABC links"] if DN else SETN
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

import gzip
LF = f"{R}/../paper_figures/figure3/source_data/peakachu_"; LPS = []
for r_ in (5000, 10000):
    for l in gzip.open(f"{LF}{r_}.loops.0.7.bedpe.gz", "rt"):
        x = l.split()
        if x[0] == x[3]: LPS.append((x[0], int(x[1]), int(x[2]), int(x[4]), int(x[5])))
LC = np.array([x[0] for x in LPS]); LI_ = np.array([x[1:] for x in LPS], np.int64)
inp2 = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp2 = dict(zip(inp2[0], inp2[2]))
def anchors(rc, rs, re_):  # region x loop, each anchor; regions extended by 30 kb
    N = len(rc); return [inc(*join(rc, rs - 30000, re_ + 30000, LC, LI_[:, k], LI_[:, k + 1]), (N, len(LC))) for k in (0, 2)]
def onloop(A, i, j): return both(A[0], i, A[1], j) | both(A[1], i, A[0], j)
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
    AC = anchors(rc, rs, re_); lo_ = onloop(AC, P[:, 0], P[:, 1]); lo_ = np.where(se >= 0, SEE.on_loop.values[np.maximum(se, 0)] == 1, lo_); nall = int(((d > 25000) | (se >= 0)).sum()); keep = ((d > 25000) | (se >= 0)) & lo_; P, d, se = P[keep], d[keep], se[keep]; nE = len(P)
    if not nE: return None
    PW = {w: inc(*join(rc, rs - w, re_ + w, cc[:n], tp[:n], tp[:n] + 1), (N, n)) for w in (2500, 5000)}
    def match(strict):
        g_ = ty * 20 + rf if strict else ty * 3; pool = {v: (lambda o: o[np.argsort(gp[o], kind="stable")])(np.flatnonzero(g_ == v)) for v in np.unique(g_)}; out = np.full((nE, NM, 2), -1, np.int64); cnt_ = np.zeros(nE, int)
        for va in pool:
            for vb in pool:
                E1 = np.flatnonzero((g_[P[:, 0]] == va) & (g_[P[:, 1]] == vb)); A_, B_ = pool[va], pool[vb]; gA, gB = gp[A_], gp[B_]
                for _ in range(600):
                    E1 = E1[cnt_[E1] < NM]
                    if not len(E1): break
                    if False: c0 = ci[P[E1, 0]].astype(np.int64) * BIG; lo, hi = np.searchsorted(gA, c0), np.searchsorted(gA, c0 + BIG); i = A_[lo + (rng.random(len(E1)) * (hi - lo)).astype(int)]
                    else: i = A_[rng.integers(0, len(A_), len(E1))]
                    sg = rng.choice([-1, 1], len(E1)); u, v = np.where(sg > 0, .9, 1.1), np.where(sg > 0, 1.1, .9); l, h_ = np.searchsorted(gB, gp[i] + sg * d[E1] * u, "left"), np.searchsorted(gB, gp[i] + sg * d[E1] * v, "right"); ok = h_ > l; e, i, l, h_ = E1[ok], i[ok], l[ok], h_[ok]; j = B_[l + (rng.random(len(e)) * (h_ - l)).astype(int)]; kk = np.minimum(i, j) * N + np.maximum(i, j); s_ = np.minimum(np.searchsorted(key, kk), len(key) - 1); ok = (key[s_] != kk) & (ci[i] == ci[j]) & (i != j); e, i, j = e[ok], i[ok], j[ok]; out[e, cnt_[e]] = np.c_[i, j]; cnt_[e] += 1
        return out, cnt_
    M1, M2 = match(False), match(True); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; pc, ps = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): z = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); z = z[z.q >= -np.log10(.05)]; pc, ps = z.c.values.astype(str), (z.s + z.off).values.astype(np.int64)
    S_ = np.zeros((3, 4, nE, 4), np.float32); cL = np.zeros(nE, int); pd1 = ((ty[P[:, 0]] == 0) & (ty[P[:, 1]] == 2)) | ((ty[P[:, 1]] == 0) & (ty[P[:, 0]] == 2)); lst = []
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
        def sup(i, j): return np.stack([np.where(ty[i] == 0, both(PR, i, L, j), both(PR, j, L, i)) & (np.minimum(ty[i], ty[j]) == 0) & (np.maximum(ty[i], ty[j]) == 2), both(L, i, L, j), both(PW[2500], i, L, j) | both(PW[2500], j, L, i), both(PW[5000], i, L, j) | both(PW[5000], j, L, i)], 1)
        S_[s_, 0] = sup(P[:, 0], P[:, 1])
        for r_, (M, c_) in enumerate((M1, M2)):
            w = np.arange(NM)[None] < c_[:, None]; e, _ = np.nonzero(w); y = sup(*M[w].T); S_[s_, r_ + 1] = np.stack([np.bincount(e, y[:, v], nE) for v in range(4)], 1) / np.maximum(c_, 1)[:, None]
            if r_ == 1: z_ = onloop(AC, *M[w].T); cL = np.bincount(e[z_], minlength=nE); S_[s_, 3] = np.stack([np.bincount(e[z_], y[z_, v], nE) for v in range(4)], 1) / np.maximum(cL, 1)[:, None]
    print(t, "regions", N, "edges", nE, "promoter-distal", int(pd1.sum()), "chr19 hub", int((se >= 0).sum()), "without a matched pair", int((M1[1] == 0).sum()), int((M2[1] == 0).sum()), flush=True); b5 = mid // 5000
    return dict(t=t, nall=nall, d=d, h1=hub[P].any(1), se=se, c1=M1[1], c2=M2[1], cL=cL, S=S_)

# m81 amendment 10 (SPEC.md): Hi-C supported edges only, corrected overlap rule, three references
if __name__ == "__main__":
    with Pool(NC) as p: RS = [r for r in p.imap_unordered(one, [t for t in P79 if t in inp and os.path.exists(inp[t])], chunksize=1) if r]
    RS.sort(key=lambda r: r["t"]); TN = [r["t"] for r in RS]; tf = np.repeat(np.arange(len(RS)), [len(r["d"]) for r in RS]); cat = lambda k: np.concatenate([r[k] for r in RS]); S = np.concatenate([r["S"] for r in RS], 2); h1, se = cat("h1"), cat("se"); CN = [cat("c1"), cat("c2"), cat("cL")]; rng = np.random.default_rng(20261214); BT = rng.multinomial(len(TN), np.ones(len(TN)) / len(TN), 2000); rows = []
    print("edges", sum(r["nall"] for r in RS), "on a loop", len(tf)); far = cat("d") > 25000; noT = ~np.isin(np.array(TN)[tf], ["ETS2", "RBBP4"])
    for cn, m in {"chr19 super-enhancer hub": se >= 0, "Hub edges": far & h1, "Hub edges, without ETS2 and RBBP4": far & h1 & noT, "All edges": far}.items():
        for s_ in (0, 2):
            for v, vn in enumerate(("R0 250 bp", "share a gene", "lands within 2.5 kb", "lands within 5 kb")):
                r = dict(edges=cn, links=SETN[s_], rule=vn, n=int(m.sum()), TFs=len(np.unique(tf[m])), pct=100 * S[s_, 0, m, v].mean())
                for k, nm in enumerate(("type", "reads", "reads_loop")):
                    w = m & (CN[k] > 0); a, b = np.bincount(tf[w], S[s_, 0, w, v], len(TN)), np.bincount(tf[w], S[s_, k + 1, w, v], len(TN)); q = (BT @ a) / np.where(BT @ b > 0, BT @ b, np.nan); q = q[np.isfinite(q)]; lo, hi = np.percentile(q, [2.5, 97.5]) if len(q) else (np.nan,) * 2; r |= {f"n_{nm}": int(w.sum()), f"pairs_{nm}": int(CN[k][w].sum()), f"pct_same_{nm}": 100 * a.sum() / max(w.sum(), 1), f"matched_{nm}": 100 * b.sum() / max(w.sum(), 1), f"ratio_{nm}": a.sum() / b.sum() if b.sum() else np.nan, f"lo_{nm}": lo, f"hi_{nm}": hi}
                rows.append(r)
    T = pd.DataFrame(rows)
    with pd.ExcelWriter(f"{O}/tf_abc_hub_overlap.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w: T.to_excel(w, sheet_name="hub_edge_support_hic", index=False)
    pd.set_option("display.width", 400); pd.set_option("display.max_columns", 60); print(T.round(2).T.to_string()); u = np.unique(se[se >= 0]); print("drawn edges found", len(u), "supported (5 kb)", len(np.unique(se[(se >= 0) & (S[0, 0, :, 3] > 0)])), "2.5 kb", len(np.unique(se[(se >= 0) & (S[0, 0, :, 2] > 0)])), "current, 5 kb", len(np.unique(se[(se >= 0) & (S[2, 0, :, 3] > 0)]))); print("done")
