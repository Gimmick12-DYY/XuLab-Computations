# m84 (SPEC.md, "Side test: ranking by binding strength"), step 1: gene scores by summed activity x contact within a distance, ChIP-seq (19 TFs) and own reads (77 TFs), and ties in the current lists.
s0_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_facts_build.py").read(); exec(s0_[:s0_.index("def one(t):")]); OUT = f"{R}/m84_redo/out/strength_ranking"; os.makedirs(OUT, exist_ok=True)
RULES = {"within 20 kb": 2e4, "within 100 kb": 1e5, "no distance limit": np.inf}
def el(c, p):  # elements() of m85 with the distance of every pair; same pairs call, so same order
    E = elements(c, p); g, e, d, h = pairs(E["c"], (E["s"] + E["e"]) / 2); assert (g == E["g"]).all() and (e == E["el"]).all(); E["d"] = np.abs(d); return E
def lists(E, act, ok_el, i, pk):
    o = {}; k0 = E["keep"] & ok_el[E["el"]]; w = act[E["el"]] * E["C"]
    for r, D in RULES.items(): k = k0 & (E["d"] <= D); o[r] = np.bincount(E["g"][k], w[k], nG)
    k = ok_el[E["el"]] & pk[E["el"]] & (E["s"][E["el"]] - 1000 <= TS[E["g"]]) & (E["e"][E["el"]] + 1000 >= TS[E["g"]]); a = np.zeros(nG); np.maximum.at(a, E["g"][k], act[E["el"][k]]); o["promoter peak only"] = a
    L_, q = {}, {}
    for r, a in o.items():
        gg = np.flatnonzero((a > 0) & OK[i]); rng = np.random.default_rng(SEED + i); x = gg[np.lexsort((rng.random(len(gg)), -a[gg]))][:TOPN]; M = np.zeros(nG, bool); M[x] = True; L_[r] = M; c = a[x].min() if len(x) else 0; n = int(np.isclose(a[gg], c, rtol=1e-9).sum()) if len(x) else 0; q[f"{r}|genes"] = len(gg); q[f"{r}|tied_at_cut"] = n if len(gg) > TOPN and (a[gg] >= c * (1 - 1e-9)).sum() > TOPN else 0
    sh = w / np.where(np.bincount(E["g"], w, nG)[E["g"]] > 0, np.bincount(E["g"], w, nG)[E["g"]], 1); k = k0 & (sh >= .02); a = np.where(OK[i], np.round(np.bincount(E["g"][k], sh[k], nG), 6), 0); v = np.sort(a[a > 0])[::-1]; q["current|genes"] = len(v); q["current|tied_at_top"] = int((v == v[0]).sum()) if len(v) else 0; q["current|top_score"] = v[0] if len(v) else np.nan; q["current|score_at_cut"] = v[min(len(v), TOPN) - 1] if len(v) else np.nan; q["current|tied_at_cut"] = int((v == v[TOPN - 1]).sum()) if len(v) > TOPN and v[TOPN] == v[TOPN - 1] else 0; return L_, q
def run1(a):
    t, src = a; i = TFS.index(t)
    if src == "chip":
        fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = el(c, p); act = peak_activity(E, S); ok = act > 0; L0_ = LIST[t]
    else:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c, p = np.array([], str), np.array([], np.int64)
        if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]); P = P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
        E = el(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); act = r / n * 1e6; ok = r >= 5; L0_ = OWN[i]
    assert (gene_list(E, act, ok, i) == L0_).all(), a; L_, q = lists(E, act, ok, i, has(E, c, p)); print(t, src, flush=True); return t, src, L_, dict(TF=t, source=src, **q)
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: RS = p.map(run1, [(t, "chip") for t in CT] + [(t, "own") for t in TFS], chunksize=1)
    o = {f"{src}|{r}": np.zeros((len(TFS), nG), bool) for src in ("chip", "own") for r in RS[0][2]}
    for t, src, L_, q in RS:
        for r, M in L_.items(): o[f"{src}|{r}"][TFS.index(t)] = M
    np.savez_compressed(f"{OUT}/lists.npz", tfs=np.array(TFS), genes=np.array(UG), **o); Q = pd.DataFrame([x[3] for x in RS]); Q.to_csv(f"{OUT}/ties.tsv", sep="\t", index=False)
    for s in ("chip", "own"): q = Q[Q.source == s]; print("@@TIES", s, "TFs", len(q), {c: int((q[c] > 0).sum()) for c in q if c.endswith("tied_at_cut")}, "current: TFs with more than 1,000 genes tied at the top score", int((q["current|tied_at_top"] > 1000).sum()), list(q.TF[q["current|tied_at_top"] > 1000]), "cut inside a tie", list(q.TF[q["current|tied_at_cut"] > 0]))
    print(Q.to_csv(sep="|", index=False)); print("done")
