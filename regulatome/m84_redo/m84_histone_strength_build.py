# m84 (SPEC.md, "Histone marks under the strength rule"), step 1: rule A gene lists (strength within 100 kb, top 1,000) with own reads, own x H3K27ac, own x H3K27me3 and own x both as the activity. H3K27me3 only when its tagAlign and the scale of m84_histone_build.py exist.
s1_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(s1_[:s1_.index("def lists(")]); hb_ = open(f"{R}/m84_redo/m84_histone_build.py").read(); CHS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
HVD = f"{R}/m84_redo/out/histone_variants"; OD = f"{R}/m84_redo/out/histone_variants_strength"; os.makedirs(OD, exist_ok=True); FAC, FME, FQ = f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", f"{HVD}/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz", f"{HVD}/build_counts.tsv"; ME = os.path.exists(FME)
exec(hb_[hb_.index("def marks(f):"):hb_.index("def elements(t):")])
def runh(t):
    i = TFS.index(t); f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c, p = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]); P = P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
    E = el(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); a = r / n * 1e6; ok = r >= 5; K = {m: rpm(m, E["c"], E["s"], E["e"]) for m in MK}; A = {"own": a, "ac": np.sqrt(a * K["ac"])}
    if ME: A["me3"] = np.sqrt(a * K["me3"]); A["both"] = np.sqrt(a * (K["ac"] + SCALE * K["me3"]))
    k = E["keep"] & ok[E["el"]] & (E["d"] <= 1e5); o, q = {}, dict(TF=t, usable_elements=int(ok.sum()))
    for v, act in A.items(): s = np.bincount(E["g"][k], act[E["el"][k]] * E["C"][k], nG); x = np.flatnonzero((s > 0) & OK[i]); rng = np.random.default_rng(SEED + i); M = np.zeros(nG, bool); M[x[np.lexsort((rng.random(len(x)), -s[x]))][:TOPN]] = True; o[v] = M; q.update({f"{v}|genes_with_score": len(x), f"{v}|usable_elements_with_zero_activity": int((ok & (act == 0)).sum())})
    print(t, flush=True); return t, o, q
if __name__ == "__main__":
    setup(); assert set(np.unique(GA.chr.astype(str))) & set(CHS); MK = {"ac": marks(FAC)}; SCALE = 1.
    if ME: MK["me3"] = marks(FME); SCALE = float(pd.read_csv(FQ, sep="\t").scale_me3.iloc[0]); assert SCALE != 1
    print({m: x[2] for m, x in MK.items()}, "reads, factor", SCALE, flush=True)
    with Pool(min(NC, 6)) as p: RS = p.map(runh, TFS, chunksize=1)
    L = {v: np.array([x[1][v] for x in RS]) for v in RS[0][1]}; z = np.load(f"{R}/m84_redo/out/list_rule_A_strength_top1000/binding_bc_lists.npz", allow_pickle=True); assert (z["tfs"].astype(str) == np.array(TFS)).all() and (L["own"] == z["M"]).all(); print("@@CHECK own lists equal rule A")
    np.savez_compressed(f"{OD}/lists.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **L); Q = pd.DataFrame([x[2] for x in RS]); Q.to_csv(f"{OD}/counts.tsv", sep="\t", index=False); print("@@COUNTS sum"); print(Q.sum(numeric_only=True).to_string()); print("done")
