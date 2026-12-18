# m84 (SPEC.md, "Added: several genes per peak only with evidence"). usage: call | build | score chip | score ours
import sys, os; AV = sys.argv[:]; WH = AV[1]; BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; RP_ = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; RULE_ = "hard 100 kb, share 0.02"; SO = f"{BD}/out/super_enhancers"; RULES_ = ("every", "one_SE", "one_SE_own_call", "one_promoter_SE", "one_promoter", "one")
if WH == "call":
    import subprocess; os.makedirs(SO, exist_ok=True); env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}; env.update(PATH="/work/users/d/y/dyy12/conda/envs/atac/bin:" + env["PATH"], TMPDIR=SO); f = f"{BD}/../m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz"; subprocess.run(["macs2", "callpeak", "-t", f, "-f", "BED", "-g", "hs", "-q", "0.01", "--nomodel", "--extsize", "200", "-n", "h3k27ac_hek293t", "--outdir", SO, "--tempdir", SO], env=env, check=True)
elif WH == "build":
    sys.argv = ["x", "raw"]; s_ = open(f"{BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1])
    def supers():  # as ROSE: H3K27ac peaks outside 2.5 kb of a gene start, stitched within 12.5 kb, ranked by reads, cut where the scaled curve has slope 1
        P = pd.read_csv(f"{SO}/h3k27ac_hek293t_peaks.narrowPeak", sep="\t", header=None); P = P[P[0].isin(CHS)]; rw = []
        for c in CHS:
            x = P[P[0] == c].sort_values(1); t = np.sort(PS[PC == c] + 250); s, e = x[1].values, x[2].values; k = np.searchsorted(t, e - 2500, "left") >= np.searchsorted(t, s + 2500, "right") if len(t) else np.ones(len(s), bool); s, e = s[k], e[k]
            if len(s): m = np.maximum.accumulate(e); i = np.flatnonzero(np.r_[True, s[1:] > m[:-1] + 12500]); rw += [(c, a, b, n) for a, b, n in zip(s[i], m[np.r_[i[1:] - 1, len(s) - 1]], np.diff(np.r_[i, len(s)]))]
        Q = pd.DataFrame(rw, columns=["chrom", "start", "end", "peaks"]); Q["rpm"] = rpm("ac", Q.chrom.values.astype(str), Q.start.values, Q.end.values); Q = Q.sort_values("rpm").reset_index(drop=True); y = Q.rpm.values / Q.rpm.max(); j = int(np.argmin(y - np.arange(len(y)) / len(y))); Q["super"] = np.arange(len(Q)) > j; Q.to_csv(f"{SO}/stitched_enhancers_hek293t.tsv", sep="\t", index=False); z = Q[Q["super"]]; print(f"@@SE H3K27ac peaks {len(P)}, stitched enhancers {len(Q)}, super-enhancers {len(z)}, median length {(z.end - z.start).median():.0f}, Mb {(z.end - z.start).sum() / 1e6:.1f}, share of the reads {100 * z.rpm.sum() / Q.rpm.sum():.0f} %", flush=True); return z
    def inside(X, E, n):
        o = np.zeros(n, bool)
        for c in CHS:
            z = X[X.chrom == c].sort_values("start"); m = np.flatnonzero(E["c"] == c)
            if len(z): j = np.searchsorted(z.start.values, E["e"][m], "left"); o[m] = (j > 0) & (np.maximum.accumulate(z.end.values)[np.maximum(j - 1, 0)] > E["s"][m])
        return o
    def one(a):
        t, src = a; i = TFS.index(t)
        if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]
        else:
            f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None) if os.path.exists(f) and os.path.getsize(f) else None; P = P[P[8] >= -np.log10(.05)] if P is not None else None; S = [(P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float))] if P is not None and len(P) else None
        L = {k: np.zeros(nG, bool) for k in (*RULES_, *[f"{r}_near" for r in RULES_], "extra_SE", "extra_other")}; q = dict(TF=t, source=src); E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])) if S else None
        if E is None: return q, L
        a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e, d, sl = E["g"][k], E["el"][k], E["d"][k], E["slf"][k]; w = np.sqrt(a * rpm("me3" if t in RP_ else "ac", E["c"], E["s"], E["e"]))[e] * E["C"][k]; s = np.bincount(g, w, nG); h = E["keep"][k] & (w > 0) & (w >= .02 * s[g]) & OK[i][g]; g, e, d, w, sl = g[h], e[h], d[h], w[h], sl[h]; o = np.lexsort((d, -w, e)); g, e, sl = g[o], e[o], sl[o]; d = d[o]; b = np.r_[True, e[1:] != e[:-1]] if len(e) else np.zeros(0, bool); se, so = inside(SE, E, len(a)), inside(SE2, E, len(a))
        R_ = {"every": np.ones(len(g), bool), "one": b, "one_promoter": b | sl, "one_promoter_SE": b | sl | se[e], "one_SE": b | se[e], "one_SE_own_call": b | so[e], "extra_SE": se[e] & ~b, "extra_other": ~se[e] & ~b}; n = np.bincount(e, minlength=len(a)); mu = n > 1; pr = np.bincount(e, sl, len(a)) > 1
        for r, m in R_.items():
            L[r][g[m]] = True
            if r in RULES_: L[f"{r}_near"][g[m & (d <= 20000)]] = True
        q.update(peaks=len(a), peaks_in_SE=int(se.sum()), peaks_in_SE_own_call=int(so.sum()), linking_peaks=int((n > 0).sum()), linking_in_SE=int(((n > 0) & se).sum()), multi=int(mu.sum()), multi_in_SE=int((mu & se).sum()), multi_shared_promoter=int((mu & ~se & pr).sum()), multi_other=int((mu & ~se & ~pr).sum())); q["still_multi"] = int((np.bincount(e[R_["one_promoter_SE"]], minlength=len(a)) > 1).sum()); return q, L
    setup(); MK = {m: marks(f) for m, f in FM.items()}; SE2 = supers(); SE = pd.read_csv("/work/users/d/y/dyy12/XuLab/results_3d_model/se_sedb/HEK293T_WT_SEdb_SE_02_1951_hg38.bed", sep="\t", header=None).iloc[:, :3]; SE.columns = ["chrom", "start", "end"]; hv = [bool(((SE2.chrom == r.chrom) & (SE2.start < r.end) & (SE2.end > r.start)).any()) for r in SE.itertuples()]; print(f"@@SE SEdb {len(SE)} super-enhancers, {sum(hv)} of them overlap ours"); JB = [(t, "chip") for t in CT] + [(t, "own") for t in TFS]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    Z = np.load(f"{OB}/lists_link_strength_six_raw.npz", allow_pickle=True); out = {}
    for (t, s), (_, L) in zip(JB, RS):
        i = TFS.index(t); assert (L["every"] == Z[f"{s}|{'me3' if t in RP_ else 'ac'}|{RULE_}"][i]).all(), (t, s)
        for k, l in L.items(): out.setdefault(f"{s}|{k}", np.zeros((len(TFS), nG), bool))[i] = l
    np.savez_compressed(f"{SO}/lists_several_genes_only_with_evidence.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **out); C = pd.DataFrame([r[0] for r in RS]).fillna(0); C.to_csv(f"{SO}/counts.tsv", sep="\t", index=False); print("every-gene lists equal the saved ones", len(JB)); c = C.groupby("source").sum(numeric_only=True); c19 = C[C.TF.isin(CT)].groupby("source").sum(numeric_only=True)
    for n, x in (("all TFs", c), ("19 ChIP TFs", c19)):
        for s in x.index: v = x.loc[s]; print(f"@@SEC {n} {s} | linking peaks {int(v.linking_peaks)}, in a super-enhancer {100 * v.linking_in_SE / v.linking_peaks:.1f} % | all peaks {int(v.peaks)}, in SEdb {100 * v.peaks_in_SE / v.peaks:.1f} %, in our own call {100 * v.peaks_in_SE_own_call / v.peaks:.1f} % | with 2 or more genes {int(v.multi)} = {100 * v.multi / v.linking_peaks:.1f} % | of these in a super-enhancer {100 * v.multi_in_SE / v.multi:.1f} %, shared promoter {100 * v.multi_shared_promoter / v.multi:.1f} %, other {100 * v.multi_other / v.multi:.1f} % | 2 or more genes under one + promoter + super-enhancer {100 * v.still_multi / v.linking_peaks:.1f} %")
else:
    MD = AV[2]; c_ = open(f"{BD}/m84_chip_sites.py").read(); exec(c_[:c_.index("D = {}; G = [")]); Z = np.load(f"{SO}/lists_several_genes_only_with_evidence.npz", allow_pickle=True); assert (Z["tfs"].astype(str) == np.array(TF)).all() and (Z["genes"].astype(str) == M8["genes"].astype(str)).all(); s = {"chip": "chip", "ours": "own"}[MD]; T0 = T & OK; n_ = 0
    for g, u in (("19 ChIP TFs", u19), ("77 TFs", np.ones(len(TF), bool))):
        if s == "chip" and g[0] == "7": continue
        ID = np.flatnonzero(u); tg = OK[ID].any(0); B = Z[f"{s}|one"] & OK
        for k in (*RULES_, "extra_SE", "extra_other"):
            n_ += 1; L = Z[f"{s}|{k}"] & OK; L = L & ~B if k.startswith("extra") else L; H, S, n = draws(L, ID, T0, 20306000 + 200 * n_ + (s == "own") * 5000); q = S.sum(0); G, K, l, h = n.sum(), T0[ID].sum(), n[n > 0], H.sum(); fr = "" if k.startswith("extra") else f" | only beyond 20 kb {100 * (L & ~Z[s + '|' + k + '_near'])[ID].sum() / G:.1f} %"; sw = "" if k.startswith("extra") else (lambda f: f" | own over swapped {f['own_over_swapped']:.3f} p {f['swap_p']:.4f}")(full(L, u, T0, 20306100 + n_)); print(f"@@SES {MD} {g} | {k} | lists {len(l)} | median {np.median(l):.0f} | pairs {G}{fr} | TFs per gene {np.median(L[ID].sum(0)[tg]):.0f} | hits {h} | precision {100 * h / G:.2f} ({100 * q.mean() / G:.2f}) | recall {100 * h / K:.1f} ({100 * q.mean() / K:.1f}) | ratio {h / q.mean():.3f} ({h / np.percentile(q, 97.5):.3f} to {h / max(np.percentile(q, 2.5), .5):.3f}){sw}", flush=True)
print("done")
