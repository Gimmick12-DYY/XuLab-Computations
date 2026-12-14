# m81 amendment 8 (SPEC.md): tables for the picture of the super-enhancer example hub: regions, edges, ABC links behind the support, genes, loops.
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
FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; HD = f"{R}/m2c_abc_canonical/inputs/hic5kb_fixed"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); CHS = sorted(set(cc[:n])); CI = {c: i for i, c in enumerate(CHS)}; BIG = 400000000; NM = 10; FINE = "reads" in sys.argv; SX = "_reads" if FINE else ""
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
import json, gzip
inp2 = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp2 = dict(zip(inp2[0], inp2[2])); SD = f"{R}/../paper_figures/figure3/source_data"; OF = f"{O}/se_hub_fig"; os.makedirs(OF, exist_ok=True)
ED = {k: dict(S1=[set(), set(), set()], S2=[set(), set(), set()], g=set()) for k in range(len(SEE))}; LKS = {}; NI = {}; sc1 = {}
for t in sorted({t for x in SEE.tfs for t in x.split(",")}):
    a = P79.index(t); X = pd.read_csv(inp2[t], header=None, sep="\t", usecols=[0])[0].astype(str).values; cl = [str(x).split(";") for x in pd.read_csv(inp[t], sep="\t", usecols=["regions"]).regions]; X = np.array(sorted({x for x in X if x.startswith("chr19:")} | {x for c in cl for x in c if x.startswith("chr19:")})); rc, rs, re_ = reg(X); N = len(X); ix = {x: i for i, x in enumerate(X)}; mid = (rs + re_) // 2
    node = np.where((rs < SE[1]) & (re_ > SE[0]), "SE", np.where((mid > W0) & (mid <= W1), (mid // 10000).astype(str), "")); P = set()
    for c in cl:
        v = sorted(ix[x] for x in c if x in ix); P.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)) if (t,) + tuple(sorted((node[v[x]], node[v[y]]))) in SEK)
    ra, rg = join(rc, rs, re_, cc[:n], tp[:n] - 250, tp[:n] + 250); PR = inc(ra, rg, (N, n)); isP = np.asarray(PR.sum(1)).ravel() > 0; x, _ = join(rc, rs, re_, GA.chr.values.astype(str), GA.tss.values.astype(np.int64) - 250, GA.tss.values.astype(np.int64) + 250); isQ = np.zeros(N, bool); isQ[x] = True; ty = np.where(isP, 0, np.where(isQ, 1, 2))
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; z = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); z = z[z.q >= -np.log10(.05)]; pc, ps = z.c.values.astype(str), (z.s + z.off).values.astype(np.int64)
    for i in {i for p in P for i in p}: NI.setdefault(node[i], set()).add((int(rs[i]), int(re_[i])))
    for s_, nm in enumerate(SETN):
        if nm == SETN[2]: g, s1, e1, pr = cur(t, a, pc, ps); sh = np.zeros(len(g))
        else: z = np.load(f"{O}/links/{t}.{'E-peak' if nm == SETN[0] else 'E-atac'}.A-own.npz"); k = z["reads"] >= 5; g, s1, e1, sh = [z[x][k] for x in ("gene", "start", "end", "share")]
        x, y = join(rc, rs, re_, cc[g], s1, e1); L = inc(x, g[y], (N, n)); SH = {}
        for u, v, w in zip(x, g[y], sh[y]): SH[u, v] = max(SH.get((u, v), 0), w)
        for i, j in P:
            k = SEK[(t,) + tuple(sorted((node[i], node[j])))]; com = np.intersect1d(L[i].indices, L[j].indices); use = []
            if len(com): ED[k]["S2"][s_].add(t); use += [(q, v) for q in (i, j) for v in com]
            if sorted((ty[i], ty[j])) == [0, 2]:
                ED[k]["pd"] = True; p, d_ = (i, j) if ty[i] == 0 else (j, i); gg = np.intersect1d(PR[p].indices, L[d_].indices)
                if len(gg): ED[k]["S1"][s_].add(t); use += [(d_, v) for v in gg]
            if s_ == 0:
                for q, v in use: LKS.setdefault((node[q], int(v)), {})[t] = float(SH[q, v])
print("edges: new EP", sum(bool(e["S1"][0]) for e in ED.values()), "same gene", sum(bool(e["S2"][0]) for e in ED.values()), "promoter-distal", sum("pd" in e for e in ED.values()), "current EP", sum(bool(e["S1"][2]) for e in ED.values()), "current same gene", sum(bool(e["S2"][2]) for e in ED.values()))
LB = {}; CL = {}
for q in SEE.itertuples(): LB[q.a], LB[q.b], CL[q.a], CL[q.b] = q.label_a, q.label_b, q.cls_a, q.cls_b
NI["SE"] |= {SE}; ids = sorted(NI, key=lambda i: min(NI[i])); assert len(ids) == 32; AP = {}
for t in P79:
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
    if os.path.exists(f) and os.path.getsize(f): z = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); z = z[(z.q >= -np.log10(.05)) & (z.c == "chr19")]; AP[t] = (z.s + z.off).values
RG = pd.DataFrame([dict(id=i, start=min(x for x, _ in NI[i]), end=max(y for _, y in NI[i]), n_TFs=sum(bool(((p + 250 > min(x for x, _ in NI[i])) & (p - 250 < max(y for _, y in NI[i]))).any()) for p in AP.values()), SE=int(i == "SE"), promoter=LB[i] if CL[i] == "promoter" else "-", label=LB[i], cls=CL[i]) for i in ids]); RG.to_csv(f"{OF}/regions.tsv", sep="\t", index=False)
EO = pd.DataFrame([dict(id1=q.a, id2=q.b, TFs=q.tfs, cls="EP" if ED[k]["S1"][0] else "SG" if ED[k]["S2"][0] else "N", supporting_TFs=",".join(sorted(ED[k]["S1"][0] | ED[k]["S2"][0])) or "-", shares_gene=int(bool(ED[k]["S2"][0])), current=int(bool(ED[k]["S1"][2] | ED[k]["S2"][2])), on_loop=q.on_loop) for k, q in enumerate(SEE.itertuples())]); EO.to_csv(f"{OF}/edges.tsv", sep="\t", index=False)
LO = pd.DataFrame([dict(id=i, gene=UG[g], TSS=int(tp[g]), in_window=int(cc[g] == "chr19" and W0 < tp[g] <= W1), TFs=",".join(sorted(v)), share=max(v.values())) for (i, g), v in LKS.items()]).sort_values("share", ascending=False); LO.to_csv(f"{OF}/links.tsv", sep="\t", index=False)
J = pd.DataFrame(json.load(open(f"{SD}/se_refseq_select.json"))["ncbiRefSeqSelect"]); J = J[(J.txEnd > W0) & (J.txStart < W1)]; sup = set(LO.gene); GO = pd.DataFrame([dict(gene=q.name2, start=q.txStart, end=q.txEnd, strand=q.strand, TSS=q.txStart if q.strand == "+" else q.txEnd, supported=int(q.name2 in sup)) for q in J.itertuples()]); GO.to_csv(f"{OF}/genes.tsv", sep="\t", index=False)
lp = set()
for r_ in (5000, 10000):
    for l in gzip.open(f"{SD}/peakachu_{r_}.loops.0.7.bedpe.gz", "rt"):
        x = l.split()
        if x[0] == x[3] == "chr19":
            a, b = sorted(((int(x[1]) + int(x[2])) // 2, (int(x[4]) + int(x[5])) // 2))
            if a >= W0 and b <= W1: lp.add((a // 10000 * 10000, b // 10000 * 10000))
LP = pd.DataFrame(sorted(lp), columns=["a1", "a2"]); LP.to_csv(f"{OF}/loops.tsv", sep="\t", index=False); print("supported genes without a RefSeq Select model in the window", sorted(set(LO.gene[LO.in_window == 1]) - set(GO.gene)), "genes outside the window", sorted(set(LO.gene[LO.in_window == 0])), "region-gene links", len(LO), "in window", int(LO.in_window.sum()), "loops", len(LP))
for d in (RG.drop(columns=["label", "cls"]), EO, LO.drop(columns="TSS").round(3), GO, LP): print(d.to_csv(sep="\t", index=False))
print("done")
