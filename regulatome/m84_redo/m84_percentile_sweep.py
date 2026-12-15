# m84: percentile cutoffs in place of fixed numbers, own-binding ABC model (SPEC.md, "Percentile cutoffs"). Diagnostic, the rule does not change.
_u = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_activity_sweep.py").read(); exec(_u[:_u.index('if __name__ == "__main__":')])
KEEP = [75, 50, 25, 10]; WAY = {"elements by reads": "el", "links by share": "share", "links by reads x contact": "rxc", "genes by summed share": "gene"}; ST = {"current rule": None} | {f"{w}, top {k} %": (v, k) for w, v in WAY.items() for k in KEEP}
def top(v, k): return v >= np.percentile(v, 100 - k) if len(v) else np.zeros(0, bool)
def one(t):
    i = TFS.index(t); P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(.05)]; Y, _ = ends(f"{FR}/TF.{t}.bed.gz"); E = build(P.c.values.astype(str), (P.s + P.off).values.astype(np.int64), "all"); act = cnt(Y, E["c"], E["s"], E["e"]).astype(float); N = act[E["el"]] * E["C"]; S = np.bincount(E["g"], N, nG); sh = N / np.where(S[E["g"]] > 0, S[E["g"]], 1); res, floor = {}, {}
    base = E["keep"] & (act[E["el"]] >= 5) & (sh >= .02) & OK[i][E["g"]]
    def lists(L):
        a = np.bincount(E["g"][L], sh[L], nG); mx = np.zeros(nG); np.maximum.at(mx, E["g"][L], act[E["el"][L]]); gg = np.flatnonzero((a > 0) & OK[i]); rng = np.random.default_rng(SEED + i); o = gg[np.lexsort((rng.random(len(gg)), -mx[gg], -np.round(a[gg], 6)))]; A = np.zeros(nG, bool); M = A.copy(); A[o] = True; M[o[:TOPN]] = True; return A, M, o
    for nm, s in ST.items():
        if s is None: A, M, O0 = lists(base); res[nm] = (A, M); continue
        w, k = s
        if w == "el":  # percentile of the elements with a read, no fixed read floor
            e1 = act > 0; th = np.percentile(act[e1], 100 - k) if e1.any() else np.inf; floor[k] = th; A, M, _ = lists(E["keep"] & (act[E["el"]] >= max(th, 1)) & (sh >= .02) & OK[i][E["g"]])
        elif w == "gene": n = int(np.ceil(len(O0) * k / 100)); A = np.zeros(nG, bool); M = A.copy(); A[O0[:n]] = True; M[O0[:min(n, TOPN)]] = True
        else: L = base.copy(); j = np.flatnonzero(base); L[j] = top((sh if w == "share" else N)[j], k); A, M, _ = lists(L)
        res[nm] = (A, M)
    return t, res, dict(TF=t, reads=sum(len(v) for v in Y.values()), links_now=int(base.sum()), genes_now=len(O0), median_share=float(np.median(sh[base])) if base.any() else np.nan, **{f"reads_floor_top{k}": v for k, v in floor.items()}, **{f"{n}: genes": int(v[0].sum()) for n, v in res.items()})
if __name__ == "__main__": m = _u[_u.index('if __name__ == "__main__":'):]; a, b = m.index('    I = pd.DataFrame('), m.index('out = []\n'); m = m[:a] + '    I = pd.DataFrame([RS[t][1] for t in TFS]); print(I.describe().round(2).to_string()); ' + m[b:]; m = m.replace("sweep.csv", "percentile_sweep.csv").replace("current_rule_links.csv", "percentile_per_TF.csv").replace("lists.npz", "percentile_lists.npz").replace('"activity_cutoff_sweep"', '"percentile_cutoff_sweep"').replace('"own_binding_link_make_up"', '"percentile_genes_per_TF"').replace('if __name__ == "__main__":', "if True:"); exec(m)
