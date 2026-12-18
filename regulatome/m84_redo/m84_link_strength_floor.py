# m84 (SPEC.md, "Added: links by their own strength instead of the share"): lists up to 2 Mb with a floor on activity x contact. usage: raw | imp
import sys; MODE = sys.argv[1]; assert MODE in ("raw", "imp"); B_ = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"
if MODE == "raw": src_p = open(f"{B_}/m84_peak_regions_100kb.py").read(); exec(src_p[:src_p.index("def one(a_):")].replace("LIM = 1e5", "LIM = 2e6")); SRC = {"chip": "ChIP-seq", "own": "raw, q 0.05", "std": "raw, p 1e-5 and q 1e-2"}
else: src_h = open(f"{B_}/m84_imputed_histone_build.py").read(); exec(src_h[:src_h.index("\ndef job(t):")]); SRC = {"impq": "imputed unmasked, q 0.05", "impstd": "imputed unmasked, p 1e-5 and q 1e-2"}
FL = {"20 kb": 20000, "50 kb": 50000, "100 kb": 100000, "250 kb": 250000}; MN = {"ac": "x H3K27ac", "me3": "x H3K27me3"}
def job(a_):
    t, src = a_
    if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); a = peak_activity(E, S) if E is not None else None
    elif MODE == "raw":
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if not (os.path.exists(f) and os.path.getsize(f)): return t, src, None
        P = pd.read_csv(f, sep="\t", header=None); P = P[(P[7] > 5) & (P[8] > 2)] if src == "std" else P[P[8] >= -np.log10(.05)]
        if not len(P): return t, src, None
        c, p, v = P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float); E = regions(c, p); a = peak_activity(E, [(c, p, v)]) if E is not None else None
    else:
        f = f"{OB}/imputed_sites_signal/{t}.summits.tsv.gz"
        if not os.path.exists(f): return t, src, None
        D = pd.read_csv(f, sep="\t"); K = D[D.q >= -np.log10(.05)] if src == "impq" else D[(D.p > 5) & (D.q > 2)]; K = K[MAP[K.bin.values]]
        if not len(K): return t, src, None
        z = K.groupby("bin").signal.max(); E = bins_el(z.index.values); a = z.values / np.median(z.values)
    if E is None: return t, src, None
    k = np.flatnonzero(E["d"] <= 2e6); g, e, d, C, kp = E["g"][k], E["el"][k], E["d"][k], E["C"][k], E["keep"][k]; o = {}
    for v in MN: act = np.sqrt(a * rpm(v, E["c"], E["s"], E["e"])); w = act[e] * C; h = d <= 1e5; S_ = np.bincount(g[h], w[h], nG); q = np.flatnonzero(kp & (w > 0) & OK[TFS.index(t)][g]); hard = h[q] & (w[q] >= .02 * S_[g[q]]); o[v] = (act.astype(np.float32), g[q].astype(np.int32), d[q].astype(np.int32), w[q].astype(np.float32), hard)
    return t, src, o
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}; CD = {}
    for n, D_ in FL.items():
        gi = np.tile(np.arange(nG), 2); mid = np.r_[TS + D_, TS - D_].astype(float); y = np.flatnonzero(mid > 0); g, e, d, h = pairs(np.asarray(CH).astype(str)[gi[y]], mid[y]); m = g == gi[y][e]; assert np.allclose(np.abs(d[m]), D_, atol=1); CD[n] = float(np.median(contact(g[m], d[m], h[m])))
    print("median contact at distance", {k: round(v, 5) for k, v in CD.items()}, flush=True); JB = [(t, s) for s in SRC for t in (CT if s == "chip" else TFS)]
    with Pool(min(NC, 20)) as p: RS = [r for r in p.imap_unordered(job, JB, chunksize=1) if r[2] is not None]
    out, rows, FT = {}, [], []
    for s in SRC:
        for v in MN:
            X = sorted([(t, o[v]) for t, s_, o in RS if s_ == s], key=lambda x: TFS.index(x[0])); ty = float(np.median(np.concatenate([x[1][0] for x in X]))); fl = {"hard 100 kb, share 0.02": None, **{n: ty * CD[n] for n in FL}}; FT.append(dict(source=SRC[s], mark=MN[v], typical_peak_activity=ty, **{f"floor {n}": fl[n] for n in FL}))
            for n, x_ in fl.items():
                L = np.zeros((len(TFS), nG), bool)
                for t, (act, g, d, w, hard) in X:
                    i = TFS.index(t); k = np.flatnonzero(hard if x_ is None else w >= x_); L[i, g[k]] = True; z = k[np.lexsort((d[k], -w[k], g[k]))]; z = z[np.r_[True, g[z][1:] != g[z][:-1]]] if len(z) else z; HG = np.unique(g[hard])
                    rows.append(dict(TF=t, source=SRC[s], mark=MN[v], rule=n, peaks=len(act), links=len(k), linked_genes=int(L[i].sum()), linked_pct=100 * L[i].sum() / OK[i].sum(), best_over_100kb=int((d[z] > 1e5).sum()), best_over_500kb=int((d[z] > 5e5).sum()), hard_links=int(hard.sum()), hard_links_kept=int((hard if x_ is None else hard & (w >= x_)).sum()), hard_genes=len(HG), hard_genes_kept=int(L[i, HG].sum())))
                out[f"{s}|{v}|{n}"] = L
    if MODE == "raw":
        A1 = np.load(f"{OB}/lists_peak_strength.npz", allow_pickle=True); A2 = np.load(f"{OB}/lists_peak_regions_100kb.npz", allow_pickle=True); df = {f"{s}|{v}": int((out[f"{s}|{v}|hard 100 kb, share 0.02"] != ((A2[f"chip|{v}"] if s == "chip" else A1[f"{s}|{v}|100 kb"]) & OK)).sum()) for s in SRC for v in MN}
    else: A1 = np.load(f"{OB}/lists_imputed_peak_strength.npz", allow_pickle=True); df = {f"{s}|{v}": int((out[f"{s}|{v}|hard 100 kb, share 0.02"] != (A1[f"{s}|{v}|100 kb"] & OK)).sum()) for s in SRC for v in MN}
    print("check, TF-gene pairs of the hard 100 kb lists that differ from the saved ones", df); np.savez_compressed(f"{OB}/lists_link_strength_{MODE}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **out); pd.DataFrame(rows).round(3).to_csv(f"{OB}/link_strength_per_TF_{MODE}.tsv", sep="\t", index=False); FT = pd.DataFrame(FT); FT.to_csv(f"{OB}/link_strength_floors_{MODE}.tsv", sep="\t", index=False); print(FT.round(5).to_csv(sep="|", index=False)); print("done")
