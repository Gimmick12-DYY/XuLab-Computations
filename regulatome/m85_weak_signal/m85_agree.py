# m85 (SPEC.md) amendment 1: agreement of our binding with ChIP-seq of the same TF, at peaks, elements and genes.
import sys; sys.argv = ["x", "chip"]; _t = open("/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal/m85_abc.py").read(); exec(_t[:_t.index('if __name__ == "__main__":\n    setup()')])
from scipy.stats import spearmanr
SIX = list(GA_)
def links(E, act, ok_el, i, how):  # gene score by summed share (present rule) or by summed activity x contact
    N = act[E["el"]] * E["C"]; S = np.bincount(E["g"], N, nG); sh = N / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = E["keep"] & (sh >= .02) & ok_el[E["el"]]; a = np.bincount(E["g"][k], (sh if how == "share" else N)[k], nG); ne = np.bincount(E["g"][k], minlength=nG); mx = np.zeros(nG); np.maximum.at(mx, E["g"][k], act[E["el"][k]])
    gg = np.flatnonzero((a > 0) & OK[i]); rng = np.random.default_rng(SEED + i); M = np.zeros(nG, bool); M[gg[np.lexsort((rng.random(len(gg)), -mx[gg], -(np.round(a[gg], 6) if how == "share" else a[gg])))][:TOPN]] = True; return M, ne, len(gg), a
def frac(c, s, e, pc, ps, pe):
    h = np.zeros(len(c), bool)
    for ch in CHS:
        m = np.flatnonzero(c == ch); q = pc == ch
        if len(m) and q.any(): a, b = np.sort(ps[q]), np.sort(pe[q]); h[m] = np.searchsorted(a, e[m], "left") > np.searchsorted(b, s[m], "right")
    return h
def load_tf(t):
    b, pf, kind, cl = GA_[t]; X, n = bam_ends(b); D = pd.read_csv(pf, sep="\t", header=None, usecols=[0, 1, 2]); Y, m = ends(f"{FR}/TF.{t}.bed.gz"); P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 2, 8]); P = P[P[8] >= -np.log10(.05)]; E = own_elements(t)
    return t, X, n, (D[0].astype(str).values, D[1].values, D[2].values), Y, m, (P[0].astype(str).values, P[1].values, P[2].values), E
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: DAT = {r[0]: r[1:] for r in p.map(load_tf, SIX, chunksize=1)}
    RO, GL, A = [], [], {}
    for t in SIX:  # our elements of t: own reads, then every ChIP set
        _, _, _, Y, m, P, E = DAT[t]; i = TFS.index(t); own = cnt(Y, E["c"], E["s"], E["e"]); pr = np.zeros(len(E["c"]), bool)
        for ch in CHS: q = np.flatnonzero(E["c"] == ch); x = np.sort(PS[PC == ch]); pr[q] = np.searchsorted(x, E["e"][q], "left") > np.searchsorted(x + 500, E["s"][q], "right")
        pp = np.zeros(len(P[0]), bool)
        for ch in CHS: q = np.flatnonzero(P[0] == ch); x = np.sort(PS[PC == ch]); pp[q] = np.searchsorted(x, P[2][q], "left") > np.searchsorted(x + 500, P[1][q], "right")
        for how in ("share", "sum"): A[("own", t, t, how)] = links(E, own / m * 1e6, own >= 5, i, how)
        for u in SIX:
            Xu, nu, Du = DAT[u][0], DAT[u][1], DAT[u][2]; r = cnt(Xu, E["c"], E["s"], E["e"]); h = frac(*P, *Du)
            RO.append(dict(own_TF=t, ChIP_TF=u, matched=t == u, own_peaks=len(P[0]), in_ChIP_peak_pct=100 * h.mean(), distal_own_peaks=int((~pp).sum()), distal_in_ChIP_peak_pct=100 * h[~pp].mean(), rho_elements=spearmanr(own, r)[0], rho_distal=spearmanr(own[~pr], r[~pr])[0]))
            for how in ("share", "sum"): A[("chip", t, u, how)] = links(E, r / nu * 1e6, r >= 5, i, how)
    for t in SIX:
        i = TFS.index(t)
        for how in ("share", "sum"):
            O_, ne, ng, a = A[("own", t, t, how)]; s = np.array([100 * T2[i, np.random.default_rng(k).choice(np.flatnonzero(OK[i] & ~O_), O_.sum(), replace=False)].mean() for k in range(300)])
            for u in SIX: C, nc, ngc, ac = A[("chip", t, u, how)]; GL.append(dict(own_TF=t, ChIP_TF=u, matched=t == u, ranking=how, shared=int((O_ & C).sum()), expected=O_.sum() * C.sum() / OK[i].sum(), rho_gene_score=spearmanr(a[OK[i]], ac[OK[i]])[0], linked_genes_own=ng, elements_per_gene_top=ne[O_].mean(), elements_per_gene_all=ne[ne > 0].mean(), precision_own=100 * (O_ & T2[i]).sum() / O_.sum(), precision_ChIP=100 * (C & T2[i]).sum() / C.sum(), random=np.median(s), base=100 * T2[i].sum() / OK[i].sum()))
    RO, GL = pd.DataFrame(RO), pd.DataFrame(GL); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
    with pd.ExcelWriter(f"{O}/chip_agreement.xlsx") as w: RO.to_excel(w, sheet_name="peaks_elements", index=False); GL.to_excel(w, sheet_name="genes", index=False)
    chk = {t: int((A[("own", t, t, "share")][0] != OWN[TFS.index(t)]).sum()) for t in SIX}; print("present rule equals m84 (0 = same):", chk)
    print("@@MATCHED"); print(RO[RO.matched].round(3).to_string(index=False)); print("@@OTHERS, mean over the 5 other ChIP sets"); print(RO[~RO.matched].groupby("own_TF")[["in_ChIP_peak_pct", "distal_in_ChIP_peak_pct", "rho_elements", "rho_distal"]].mean().round(3).to_string())
    print("@@GENES matched"); print(GL[GL.matched].round(3).to_string(index=False)); print("@@GENES others"); print(GL[~GL.matched].groupby(["own_TF", "ranking"])[["shared", "expected", "rho_gene_score"]].mean().round(3).to_string()); print("done")
