# m84: stricter activity for the own-binding ABC model, one factor at a time (SPEC.md, "Activity cutoff sweep"). Diagnostic, the rule does not change.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps"); sys.argv = ["x", "chip"]; _t = open("/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal/m85_abc.py").read(); exec(_t[:_t.index('if __name__ == "__main__":\n    setup()')])
OUT = f"{R}/m84_redo/out/activity_sweep"; os.makedirs(OUT, exist_ok=True); XL = f"{R}/m84_redo/out/three_models/per_tf_precision_recall_three_models.xlsx"; EG = 2.7e9
D0 = dict(q=.05, prom="all", reads=5, fold=0, share=.02, pct=None)
ST = {"current rule": {}, "peaks q 0.01": dict(q=.01), "peaks q 0.001": dict(q=.001), "promoters only with an own peak": dict(prom="peak"), "at least 10 reads": dict(reads=10), "at least 20 reads": dict(reads=20), "2x own background": dict(fold=2), "4x own background": dict(fold=4), "share 0.05": dict(share=.05), "share 0.10": dict(share=.1),
      "reads x contact, top 25 %": dict(pct=75), "reads x contact, top 10 %": dict(pct=90), "combined strict": dict(q=.01, prom="peak", fold=4, share=.05)}; ST = {k: D0 | v for k, v in ST.items()}
def near(c, s, e, pc, pp, w=250):  # element touches a summit window
    h = np.zeros(len(c), bool)
    for ch in CHS: m = np.flatnonzero(c == ch); x = np.sort(pp[pc == ch]); h[m] = np.searchsorted(x - w, e[m], "left") > np.searchsorted(x + w, s[m], "right")
    return h
def build(c, p, prom):
    pk = near(PC, PS, PS + 500, c, p) if prom == "peak" else np.ones(len(PC), bool); pc = np.r_[PC[pk], c]; ps = np.r_[PS[pk], p - 250]; mc, ms, me = [], [], []
    for ch in CHS:
        x = np.sort(np.maximum(ps[pc == ch], 0))
        if not len(x): continue
        i = np.flatnonzero(np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]]); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    if not mc: return None  # no peak left
    mc, ms, me = map(np.concatenate, (mc, ms, me)); g, e, d, h = pairs(mc, (ms + me) / 2); C = contact(g, d, h); slf = (ms[e] - 250 < TS[g]) & (me[e] + 250 > TS[g]); pe = np.zeros(len(mc), bool)
    for ch in CHS: m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right")
    return dict(c=mc, s=ms, e=me, g=g, el=e, C=C, keep=slf | ~pe[e], slf=slf)
def one(t):
    i = TFS.index(t); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); pc, pp, pq = P.c.values.astype(str), (P.s + P.off).values.astype(np.int64), P.q.values; Y, _ = ends(f"{FR}/TF.{t}.bed.gz"); n = sum(len(v) for v in Y.values()); B, res, info = {}, {}, {}
    for nm, s in ST.items():
        k = (s["q"], s["prom"])
        if k not in B: q = pq >= -np.log10(s["q"]); E = build(pc[q], pp[q], s["prom"]); B[k] = (E, cnt(Y, E["c"], E["s"], E["e"]).astype(float) if E else None, int(q.sum()))
        E, act, npk = B[k]
        if E is None: res[nm] = (np.zeros(nG, bool), np.zeros(nG, bool)); continue
        ln = E["e"] - E["s"]; ok = (act >= s["reads"]) & (act >= s["fold"] * n / EG * ln); N = act[E["el"]] * E["C"]
        if s["pct"]: cand = E["keep"] & ok[E["el"]] & (N > 0); L = cand & (N >= np.percentile(N[cand], s["pct"])) if cand.any() else cand; w = N
        else: S = np.bincount(E["g"], N, nG); w = N / np.where(S[E["g"]] > 0, S[E["g"]], 1); L = E["keep"] & ok[E["el"]] & (w >= s["share"])
        a = np.bincount(E["g"][L], w[L], nG); mx = np.zeros(nG); np.maximum.at(mx, E["g"][L], act[E["el"][L]]); A = (a > 0) & OK[i]; gg = np.flatnonzero(A); rng = np.random.default_rng(SEED + i); M = np.zeros(nG, bool); M[gg[np.lexsort((rng.random(len(gg)), -mx[gg], -(a[gg] if s["pct"] else np.round(a[gg], 6))))][:TOPN]] = True; res[nm] = (A, M)
        if nm == "current rule":
            own = near(E["c"], E["s"], E["e"], pc[pq >= -np.log10(.05)], pp[pq >= -np.log10(.05)]); g, el = E["g"][L], E["el"][L]; hp = np.zeros(nG, bool); hp[g[own[el]]] = True; os_ = np.zeros(nG, bool); os_[g[E["slf"][L]]] = True; info = dict(TF=t, reads=n, peaks_q05=npk, expected_reads_500bp=n / EG * 500, pairs=int(A.sum()), no_own_peak=int((A & ~hp).sum()), reads_5_to_9=int((A & (mx < 10)).sum()), both=int((A & ~hp & (mx < 10)).sum()), through_own_promoter=int((A & os_).sum()), links=int(OK[i][g].sum()), links_5_to_9=int((OK[i][g] & (act[el] < 10)).sum()), top_no_own_peak=int((M & ~hp).sum()), top_reads_5_to_9=int((M & (mx < 10)).sum()), top_pairs=int(M.sum()))
    return t, res, info
if __name__ == "__main__":
    setup(); SK = np.zeros(len(TFS), bool); SK[np.argsort(-T2.sum(1), kind="stable")[:26]] = True; S69 = CUR.any(1); assert S69.sum() == 69; print("26 TFs with the most targets:", [t for t, s in zip(TFS, SK) if s])
    with Pool(min(NC, 8)) as p: RS = {r[0]: r[1:] for r in p.imap_unordered(one, TFS, chunksize=1)}
    bad = int((np.array([RS[t][0]["current rule"][1] for t in TFS]) != OWN).sum()); K = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True)["Own binding"]; bad2 = int((np.array([RS[t][0]["current rule"][0] for t in TFS]) != ((K > 0) & OK)).sum()); print("current rule against the final lists, genes that differ: top 1,000", bad, "| uncapped", bad2); assert bad == 0 and bad2 == 0
    I = pd.DataFrame([RS[t][1] for t in TFS]); s = I.drop(columns="TF").sum(); print("@@PAIRS", {k: round(100 * s[k] / s["pairs"], 1) for k in ("no_own_peak", "reads_5_to_9", "both", "through_own_promoter")}, "links 5-9", round(100 * s["links_5_to_9"] / s["links"], 1), "| top 1,000:", round(100 * s["top_no_own_peak"] / s["top_pairs"], 1), round(100 * s["top_reads_5_to_9"] / s["top_pairs"], 1), "| expected reads per 500 bp median", I.expected_reads_500bp.median(), I.expected_reads_500bp.min(), I.expected_reads_500bp.max()); out = []
    for nm in ST:
        for cap, z in (("no cap", 0), ("top 1,000", 1)):
            A = np.array([RS[t][0][nm][z] for t in TFS])
            for gr, u in (("69 TFs", S69), ("26 TFs, most targets", SK), ("77 TFs", np.ones(len(TFS), bool))):
                L, t2, ok = A[u], T2[u], OK[u]; n = L.sum(1); h = int((L & t2).sum()); e = (n * t2.sum(1) / ok.sum(1)).sum(); W = n > 0; H = L[W].astype(np.float32) @ t2[W].T.astype(np.float32); rng = np.random.default_rng(SEED); m = W.sum(); pm = np.array([H[rng.permutation(m), np.arange(m)].sum() for _ in range(10000)])
                out.append(dict(setting=nm, cap=cap, TFs=gr, TFs_with_links=int(m), pairs=int(n.sum()), median_genes=float(np.median(n[W])) if m else 0, TFs_over_half_of_genes=int((n > ok.sum(1) / 2).sum()), precision_pct=100 * h / max(n.sum(), 1), recall_pct=100 * h / t2.sum(), random_recall_pct=100 * e / t2.sum(), real_over_random=h / max(e, 1e-9), real_over_swapped=h / max(pm.mean(), 1e-9), swap_p=(1 + (pm >= h).sum()) / 10001))
    D = pd.DataFrame(out); D.to_csv(f"{OUT}/sweep.csv", index=False); I.to_csv(f"{OUT}/current_rule_links.csv", index=False); np.savez_compressed(f"{OUT}/lists.npz", tfs=np.array(TFS), **{f"{n}|{c}": np.array([RS[t][0][n][z] for t in TFS]) for n in ST for c, z in (("none", 0), ("1000", 1))})
    with pd.ExcelWriter(XL, engine="openpyxl", mode="a", if_sheet_exists="replace") as w: D.round(4).to_excel(w, sheet_name="activity_cutoff_sweep", index=False); I.round(4).to_excel(w, sheet_name="own_binding_link_make_up", index=False)
    print("@@SWEEP setting|TFs|pairs|median|>half|prec|recall|random recall|real/random|swap|p")
    for (c, g), q in D.groupby(["cap", "TFs"], sort=False):
        print("##", c, "|", g)
        for r in q.itertuples(): print(r.setting, r.TFs_with_links, r.pairs, round(r.median_genes), r.TFs_over_half_of_genes, f"{r.precision_pct:.2f}", f"{r.recall_pct:.2f}", f"{r.random_recall_pct:.2f}", f"{r.real_over_random:.3f}", f"{r.real_over_swapped:.3f}", f"{r.swap_p:.3f}", sep="|")
    print("done")
