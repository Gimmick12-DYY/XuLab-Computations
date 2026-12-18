# m84 (SPEC.md, "Added: links up to 100 kb next to 5 Mb"): ABC share over the elements within 100 kb of the gene start; ChIP-seq, ours at q 0.05 and at p < 1e-5 and q < 1e-2.
src_sb = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(src_sb[:src_sb.index("def lists(")]); src_hb = open(f"{R}/m84_redo/m84_histone_build.py").read(); exec(src_hb[src_hb.index("def marks(f):"):src_hb.index("def elements(t):")])
OB = f"{R}/m84_redo/out/binding_histone"; FM = {"ac": f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", "me3": f"{R}/m84_redo/out/histone_variants/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"}; LIM = 1e5
SV = {k: z[k] for z in (np.load(f"{OB}/lists.npz", allow_pickle=True), np.load(f"{OB}/lists_standard_peaks.npz", allow_pickle=True)) for k in z.files if "|" in k}
def one(a_):
    t, src = a_; i = TFS.index(t)
    if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; E = el(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); a = peak_activity(E, S); ok = a > 0
    else:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c, p = np.array([], str), np.array([], np.int64)
        if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 7, 8, 9]); P = P[(P[7] > 5) & (P[8] > 2)] if src == "std" else P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
        E = el(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); a = r / n * 1e6; ok = r >= 5
    g, e = E["g"], E["el"]; near = E["d"] <= LIM; o, L0 = {}, None; q = dict(TF=t, source=f"{src}100", elements=len(a), elements_with_signal=int((a > 0).sum()))
    for v in ("only", "ac", "me3"):
        act = a if v == "only" else np.sqrt(a * rpm(v, E["c"], E["s"], E["e"]))
        for lim in (False, True): w = act[e] * E["C"] * (near if lim else 1); S = np.bincount(g, w, nG); sh = w / np.where(S[g] > 0, S[g], 1); k = E["keep"] & ok[e] & (w > 0) & (sh >= .02); m = np.zeros(nG, bool); m[g[k]] = True; m &= OK[i]; assert lim or (m == SV[f"{src}|{v}"][i]).all(), (t, src, v)
        o[v] = m; L0 = k if v == "only" else L0; q.update({f"{v}|links": int(k.sum()), f"{v}|genes": int(m.sum()), f"{v}|elements_dropped": int(((a > 0) & (act == 0)).sum()), f"{v}|binding_only_links_dropped": int((L0 & (act[e] == 0)).sum())})
    print(t, src, flush=True); return t, src, o, q
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 12)) as p: RS = p.map(one, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std") for t in TFS], chunksize=1)
    L_ = {f"{s}|{v}": np.zeros((len(TFS), nG), bool) for s in ("chip", "own", "std") for v in ("only", "ac", "me3")}
    for t, s, o, _ in RS:
        for v, m in o.items(): L_[f"{s}|{v}"][TFS.index(t)] = m
    print("5 Mb gives the saved lists for all three sources"); pd.DataFrame([x[3] for x in RS]).to_csv(f"{OB}/counts_100kb.tsv", sep="\t", index=False); np.savez_compressed(f"{OB}/lists_100kb.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); print("done")
