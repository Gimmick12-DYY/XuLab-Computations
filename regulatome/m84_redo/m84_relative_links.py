# m84 (SPEC.md, "Added: a peak keeps the genes nearly as strong as its best one"). usage: build | score chip | score ours
import sys; AV = sys.argv[:]; WH = AV[1]; BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; RP_ = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; RULE_ = "hard 100 kb, share 0.02"; RULES_ = ("every", "relative_0.25", "relative_0.5", "one_SE", "one"); LNK_ = f"{BD}/out/binding_histone/lists_relative_links.npz"; TC = f"{BD}/out/binding_histone/relative_links_counts.tsv"
if WH == "build":
    sys.argv = ["x", "raw"]; s_ = open(f"{BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1]); SE = pd.read_csv("/work/users/d/y/dyy12/XuLab/results_3d_model/se_sedb/HEK293T_WT_SEdb_SE_02_1951_hg38.bed", sep="\t", header=None).iloc[:, :3]; SE.columns = ["chrom", "start", "end"]
    def inside(E, n):
        o = np.zeros(n, bool)
        for c in CHS:
            z = SE[SE.chrom == c].sort_values("start"); m = np.flatnonzero(E["c"] == c)
            if len(z): j = np.searchsorted(z.start.values, E["e"][m], "left"); o[m] = (j > 0) & (np.maximum.accumulate(z.end.values)[np.maximum(j - 1, 0)] > E["s"][m])
        return o
    def one(a):
        t, src = a; i = TFS.index(t)
        if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]
        else:
            f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None) if os.path.exists(f) and os.path.getsize(f) else None; P = P[P[8] >= -np.log10(.05)] if P is not None else None; S = [(P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float))] if P is not None and len(P) else None
        L = {k: np.zeros(nG, bool) for r in RULES_ for k in (r, f"{r}_near")}; q = dict(TF=t, source=src); E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])) if S else None
        if E is None: return q, L, np.zeros((0, 2))
        a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e, d = E["g"][k], E["el"][k], E["d"][k]; w = np.sqrt(a * rpm("me3" if t in RP_ else "ac", E["c"], E["s"], E["e"]))[e] * E["C"][k]; s = np.bincount(g, w, nG); mx = np.zeros(len(a)); h = E["keep"][k] & (w > 0) & (w >= .02 * s[g]) & OK[i][g]; g, e, d, w = g[h], e[h], d[h], w[h]; np.maximum.at(mx, e, w); o = np.lexsort((d, -w, e)); g, e, d, w = g[o], e[o], d[o], w[o]; b = np.r_[True, e[1:] != e[:-1]] if len(e) else np.zeros(0, bool); r = w / mx[e]; R_ = {"every": np.ones(len(g), bool), "relative_0.25": b | (r >= .25), "relative_0.5": b | (r >= .5), "one_SE": b | inside(E, len(a))[e], "one": b}; q["linking_peaks"] = int(b.sum())
        for k, m in R_.items(): L[k][g[m]] = True; L[f"{k}_near"][g[m & (d <= 20000)]] = True; n = np.bincount(e[m], minlength=len(a)); q[f"multi_{k}"] = int((n > 1).sum()); q[f"links_{k}"] = int(m.sum())
        m = R_["relative_0.5"]; f = np.flatnonzero(b[:-1] & ~b[1:] & m[1:]) if len(b) > 1 else np.zeros(0, int); return q, L, np.c_[d[f], d[f + 1]]
    setup(); MK = {m: marks(f) for m, f in FM.items()}; JB = [(t, "chip") for t in CT] + [(t, "own") for t in TFS]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    Z = np.load(f"{OB}/lists_link_strength_six_raw.npz", allow_pickle=True); out = {}
    for (t, s), (_, L, _) in zip(JB, RS):
        i = TFS.index(t); assert (L["every"] == Z[f"{s}|{'me3' if t in RP_ else 'ac'}|{RULE_}"][i]).all(), (t, s)
        for k, l in L.items(): out.setdefault(f"{s}|{k}", np.zeros((len(TFS), nG), bool))[i] = l
    np.savez_compressed(LNK_, tfs=np.array(TFS), genes=np.array(UG).astype(str), **out); pd.DataFrame([r[0] for r in RS]).fillna(0).to_csv(TC, sep="\t", index=False); print("every-gene lists equal the saved ones", len(JB))
    for n, s, w in (("ChIP-seq 19", "chip", CT), ("ours 19", "own", CT), ("ours 77", "own", TFS)): x = np.concatenate([r[2] for (t, u), r in zip(JB, RS) if u == s and t in w]); print(f"@@H3 {n} | peaks with 2 or more genes under relative 0.5: {len(x)} | median distance to the strongest gene {np.median(x[:, 0]):.0f} bp, to the second {np.median(x[:, 1]):.0f} bp | both within 1 kb {100 * (x.max(1) <= 1000).mean():.1f} %")
else:
    MD = AV[2]; c_ = open(f"{BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); Z = np.load(LNK_, allow_pickle=True); assert (Z["tfs"].astype(str) == np.array(TF)).all() and (Z["genes"].astype(str) == M8["genes"].astype(str)).all(); s = {"chip": "chip", "ours": "own"}[MD]; C = pd.read_csv(TC, sep="\t"); C = C[C.source == s].set_index("TF"); T0 = T & OK; n_ = 0
    for g, u in (("19 ChIP TFs", u19), ("77 TFs", np.ones(len(TF), bool))):
        if s == "chip" and g[0] == "7": continue
        ID = np.flatnonzero(u); c = C.reindex([TF[i] for i in ID]).fillna(0).sum(numeric_only=True)
        for k in RULES_:
            n_ += 1; L = Z[f"{s}|{k}"] & OK; H, S, n = draws(L, ID, T0, 20307000 + 200 * n_ + (s == "own") * 5000); q = S.sum(0); G, K, l, h = n.sum(), T0[ID].sum(), n[n > 0], H.sum(); far = (L & ~Z[f"{s}|{k}_near"])[ID].sum(); print(f"@@H2 {MD} {g} | {k} | lists {len(l)} | median {np.median(l):.0f} | pairs {G} | peaks with 2 or more genes {100 * c[f'multi_{k}'] / c['linking_peaks']:.1f} % | only beyond 20 kb {100 * far / G:.1f} % | hits {h} | precision {100 * h / G:.2f} ({100 * q.mean() / G:.2f}) | recall {100 * h / K:.1f} ({100 * q.mean() / K:.1f}) | ratio {h / q.mean():.3f} ({h / np.percentile(q, 97.5):.3f} to {h / max(np.percentile(q, 2.5), .5):.3f})", flush=True)
print("done")
