# m88 (SPEC.md): link table of the current rule for our peaks and the ChIP-seq peaks; loaders of m84_loop_overlap.py / m84_link_strength_floor.py
import sys; LO_BD = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo"; LO_RP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; M88 = "/work/users/d/y/dyy12/XuLab/regulatome/m88_example_search/out"
sys.argv = ["x", "raw"]; s_ = open(f"{LO_BD}/m84_link_strength_floor.py").read(); exec(s_[:s_.index('\nif __name__ == "__main__":') + 1])
for t in ["CTCF", "MAZ", "SETDB1", "ZBTB7A", "ZIC2", "ZNF768", "ZNF777"]:
    f = f"{LO_BD}/out/chip_recall/{t}_recalled_peaks.narrowPeak"
    if t in GA_: GA_[t] = (GA_[t][0], f, "narrow", GA_[t][3])
    else: GB_[t] = ([f], GB_[t][1])
def one(a):
    t, src = a; i = TFS.index(t)
    if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]
    else:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None) if os.path.exists(f) and os.path.getsize(f) else None; P = P[P[8] >= -np.log10(.05)] if P is not None else None; S = [(P[0].values.astype(str), (P[1] + P[9]).values, P[6].values.astype(float))] if P is not None and len(P) else None
    E = regions(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])) if S else None
    if E is None: return None, None
    a = peak_activity(E, S); k = np.flatnonzero(E["d"] <= 1e5); g, e, d = E["g"][k], E["el"][k], E["d"][k]; w = np.sqrt(a * rpm("me3" if t in LO_RP else "ac", E["c"], E["s"], E["e"]))[e] * E["C"][k]; s = np.bincount(g, w, nG); q = E["keep"][k] & (w > 0) & OK[i][g]; h = q & (w >= .02 * s[g]); mx = np.zeros(len(a)); np.maximum.at(mx, e[h], w[h]); G_ = np.array(UG).astype(str)
    L = pd.DataFrame(dict(TF=t, source=src, chrom=np.asarray(E["c"]).astype(str)[e[h]], start=E["s"][e[h]], end=E["e"][e[h]], gene=G_[g[h]], TSS=TS[g[h]], distance=d[h], share=(w[h] / s[g[h]]).round(4), best_gene=w[h] >= mx[e[h]]))
    Q = pd.concat([pd.DataFrame(dict(TF=t, chrom=np.asarray(x[0]).astype(str), summit=x[1], signal=x[2])) for x in S]) if src == "chip" else None; return L, Q
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}; JB = [(t, "chip") for t in CT] + [(t, "own") for t in TFS]
    with Pool(min(NC, 20)) as p: RS = p.map(one, JB, chunksize=1)
    L = pd.concat([x[0] for x in RS if x[0] is not None], ignore_index=True); C = pd.concat([x[1] for x in RS if x[1] is not None], ignore_index=True); C["signal_top_pct"] = (C.groupby("TF").signal.rank(ascending=False, pct=True) * 100).round(1)
    for n, s in (("chip_recalled", "chip"), ("raw_q0.05", "own")): q = L[L.source == s]; r = np.load(f"{LO_BD}/out/binding_histone/lists_best_gene_plus_half_as_strong_{n}.npz", allow_pickle=True)["every"]; print(s, "links", len(q), "TFs", q.TF.nunique(), "TF-gene pairs", len(q[["TF", "gene"]].drop_duplicates()), "saved lists", int(r.sum())); assert len(q[["TF", "gene"]].drop_duplicates()) == r.sum()
    L.to_csv(f"{M88}/links_100kb.tsv.gz", sep="\t", index=False); C.to_csv(f"{M88}/chip_summits.tsv.gz", sep="\t", index=False); print("ChIP TFs", CT); print("done")
