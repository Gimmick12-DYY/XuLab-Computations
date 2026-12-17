# m84 (SPEC.md, "Fact checks: ChIP-seq links against ours"), step 1: rebuild the ChIP-seq and own links of the 19 ChIP TFs with the m85 code; counts at every step, per gene score, rank and kind of the top element.
import sys; sys.argv = ["x", "chip"]; import re
_h = open("/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal/m85_hg38_fix.py").read(); W = "/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal"; N = f"{W}/out/hg38_fix"; PK = f"{N}/ZNF282_hg38_peaks.narrowPeak"; exec(_h[_h.index("def fix(s):"):_h.index("SRC = ")]); _s = fix(open(f"{W}/m85_abc.py").read()); exec(_s[:_s.index('if __name__ == "__main__":\n    setup()')])
L = np.load(f"{N}/chip_abc_lists.npz", allow_pickle=True); LIST = {k.split("|")[1]: L[k].astype(bool) for k in L.files if k.startswith(("a3", "b "))}; CT = sorted(LIST); assert len(CT) == 19; OUT = f"{R}/m84_redo/out/chip_facts"; os.makedirs(OUT, exist_ok=True)
def intervals(f, q=False):
    D = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2] + ([8] if q else [])); D = D[D[8] >= -np.log10(.05)] if q else D; n = len(D); D = D[[0, 1, 2]].drop_duplicates(); return D[0].astype(str).values, D[1].values, D[2].values, n
def frac(a, b):  # share of a overlapping b by >= 1 bp
    h = np.zeros(len(a[0]), bool)
    for ch in np.unique(a[0]):
        m = np.flatnonzero(a[0] == ch); q = b[0] == ch
        if q.any(): h[m] = np.searchsorted(np.sort(b[1][q]), a[2][m], "left") > np.searchsorted(np.sort(b[2][q]), a[1][m], "right")
    return h.mean() if len(h) else np.nan
def detail(E, act, ok_el, i, pk):  # gene_list() of m85 with everything it drops
    n_ = act[E["el"]] * E["C"]; S = np.bincount(E["g"], n_, nG); sh = n_ / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = np.flatnonzero(E["keep"] & (sh >= .02) & ok_el[E["el"]]); g, e, s = E["g"][k], E["el"][k], sh[k]; a = np.bincount(g, s, nG); mx = np.zeros(nG); np.maximum.at(mx, g, act[e]); gg = np.flatnonzero((a > 0) & OK[i]); rng = np.random.default_rng(SEED + i); rank = np.zeros(nG, int); rank[gg[np.lexsort((rng.random(len(gg)), -mx[gg], -np.round(a[gg], 6)))]] = np.arange(1, len(gg) + 1)
    o = np.lexsort((-s, g)); f = o[np.r_[True, g[o][1:] != g[o][:-1]]] if len(o) else o; near = (E["s"][e[f]] - 1000 <= TS[g[f]]) & (E["e"][e[f]] + 1000 >= TS[g[f]]); c = np.where(~pk[e[f]], 2, np.where(near, 1, 3)); cl, ds = np.zeros(nG, int), np.full(nG, np.nan); cl[g[f]] = c; ds[g[f]] = np.abs((E["s"][e[f]] + E["e"][e[f]]) / 2 - TS[g[f]]); u = np.unique(e)
    return dict(score=a, rank=rank, cls=cl, dist=ds, nel=np.bincount(g, minlength=nG)), dict(elements=len(E["c"]), elements_with_peak=int(pk.sum()), elements_promoter_only=int((~pk).sum()), elements_usable=int(ok_el.sum()), elements_linked=len(u), linked_with_peak=int(pk[u].sum()), linked_promoter_only=int((~pk[u]).sum()), links=len(k), genes_linked=len(gg), genes_top1000=min(len(gg), TOPN))
def has(E, c, p):
    o = np.zeros(len(E["c"]), bool)
    for ch in CHS: m = np.flatnonzero(E["c"] == ch); y = np.sort(p[c == ch]); o[m] = np.searchsorted(y, E["e"][m], "left") > np.searchsorted(y, E["s"][m], "left")
    return o
def one(t):
    i = TFS.index(t); fs, kd, cl, rd = ([GA_[t][1]], GA_[t][2], GA_[t][3], bam_ends(GA_[t][0])[1]) if t in GA_ else (GB_[t][0], "narrow", GB_[t][1], np.nan)
    S = [peaks(f, kd) for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = elements(c, p); pa = peak_activity(E, S); A, qa = detail(E, pa, pa > 0, i, has(E, c, p)); v = [intervals(f) for f in fs]; IC = tuple(np.concatenate([x[j] for x in v]) for j in range(3))
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; IO = intervals(f, True); P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]); P = P[P[8] >= -np.log10(.05)]; E2 = own_elements(t); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E2["c"], E2["s"], E2["e"]); B, qb = detail(E2, r / n * 1e6, r >= 5, i, has(E2, P[0].values.astype(str), (P[1] + P[9]).values))
    assert (((A["rank"] > 0) & (A["rank"] <= TOPN)) == LIST[t]).all(), ("ChIP list", t); assert (((B["rank"] > 0) & (B["rank"] <= TOPN)) == OWN[i]).all(), ("own list", t); print(t, "lists reproduced", flush=True)
    return t, A, B, IC, IO[:3], dict(TF=t, ChIP_cell=cl, ChIP_files=" + ".join(os.path.basename(x) for x in fs), ChIP_peaks_per_file=" + ".join(f"{len(x[0])}" for x in v), ChIP_summits=sum(x[3] for x in v), ChIP_peaks=len(IC[0]), our_peaks=len(IO[0]), our_summits=IO[3], ChIP_reads=rd, our_reads=n, tested_genes=int(OK[i].sum()), **{f"ChIP_{k}": x for k, x in qa.items()}, **{f"our_{k}": x for k, x in qb.items()})
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: RS = p.map(one, CT, chunksize=1)
    Q = pd.DataFrame([x[5] for x in RS]); IC, IO = {x[0]: x[3] for x in RS}, {x[0]: x[4] for x in RS}; a = np.array([[frac(IC[t], IO[u]) for u in CT] for t in CT]); b = np.array([[frac(IO[t], IC[u]) for u in CT] for t in CT]); od = ~np.eye(19, dtype=bool)
    Q["ChIP_peaks_in_our_peaks_pct"] = 100 * np.diag(a); Q["ChIP_peaks_in_other_TFs_our_peaks_pct"] = [100 * np.nanmedian(a[j][od[j]]) for j in range(19)]; Q["our_peaks_in_ChIP_peaks_pct"] = 100 * np.diag(b); Q["our_peaks_in_other_TFs_ChIP_peaks_pct"] = [100 * np.nanmedian(b[j][od[j]]) for j in range(19)]
    Q.to_csv(f"{OUT}/counts.tsv", sep="\t", index=False); np.savez_compressed(f"{OUT}/genes.npz", tfs=np.array(CT), genes=np.array(UG), **{f"{s}_{k}": np.array([x[j][k] for x in RS]) for s, j in (("chip", 1), ("own", 2)) for k in RS[0][1]}); print(Q.T.to_string()); print("done")
