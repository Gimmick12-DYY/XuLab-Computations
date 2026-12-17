# m84 (SPEC.md, "Imputed binding as the binding input"): rank of every tested gene by binding strength (activity x Hi-C contact within 100 kb), per TF and binding input; the top 1,000 must equal the saved lists.
b_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_imputed_build.py").read(); exec(b_[:b_.index("def listC(")]); KS = ["chip", "raw"] + list(VER); CNT = pd.read_csv(f"{OI}/counts_per_tf.tsv", sep="\t").set_index("TF")
def rank(E, act, i):  # listA without the cut; same seed, same tie order
    k = E["keep"] & (E["d"] <= 1e5) & (act[E["el"]] > 0); s = np.bincount(E["g"][k], act[E["el"][k]] * E["C"][k], nG); x = np.flatnonzero((s > 0) & OK[i]); rng = np.random.default_rng(SEED + i); r = np.zeros(nG, np.int32); r[x[np.lexsort((rng.random(len(x)), -s[x]))]] = np.arange(1, len(x) + 1); return r
def job(t):
    i = TFS.index(t); o = {}; f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]) if os.path.exists(f) and os.path.getsize(f) else pd.DataFrame({k: [] for k in (0, 1, 8, 9)}); P = P[P[8] >= -np.log10(.05)]; E = el(P[0].values.astype(str), (P[1] + P[9]).values.astype(np.int64)); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); o["raw"] = rank(E, np.where(r >= 5, r / n * 1e6, 0), i)
    if t in CT: fs, kd = source(t); S = [peaks(f, kd) for f in fs]; E = el(np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])); o["chip"] = rank(E, peak_activity(E, S), i)
    for v, f in VER.items():
        f = f"{UW}/{t.lower()}/{f}"; cut = CNT.loc[t, f"{'raw_bins' if v == 'raw_bins' else 'unmasked'}|cutoff_cells"]
        if not os.path.exists(f) or not np.isfinite(cut): continue
        m = (mmread(f) if v == "raw_bins" else sp.load_npz(f)).tocsr(); r = np.diff(m.indptr).astype(np.int64); del m; s = (MAP & (r >= cut)) | PB; y = r[s]; o[v] = rank(bins_el(np.flatnonzero(s)), np.where(y >= 5, y / r.sum() * 1e6, 0), i)
    print(t, {k: int(v.max()) for k, v in o.items()}, flush=True); return t, o
if __name__ == "__main__":
    setup(); off = {c: np.flatnonzero(BC == c)[0] for c in np.unique(BC)}; PB = np.zeros(len(BC), bool); PB[[off[c] + p // 1000 for c, p in zip(PC, PS + 250)]] = True; PB &= MAP
    with Pool(min(NC, 6)) as p: RS = p.map(job, TFS, chunksize=1)
    K = {k: np.zeros((len(TFS), nG), np.int32) for k in KS}
    for t, o in RS:
        for k, r in o.items(): K[k][TFS.index(t)] = r
    A = f"{R}/m84_redo/out/list_rule_A_strength_top1000"; W = {"chip": (f"{A}/chip_seq_lists.npz", "M"), "raw": (f"{A}/binding_bc_lists.npz", "M"), **{v: (f"{OI}/lists_{v if v == 'raw_bins' else 'imputed_' + v}.npz", "A") for v in VER}}
    for k, (f, x) in W.items(): z = np.load(f, allow_pickle=True)[x]; m = (K[k] > 0) & (K[k] <= 1000); bad = [t for t, a, b in zip(TFS, m, z) if (a != b).any()]; print("@@CHECK top 1,000 of", k, "TFs that differ:", bad); assert not bad
    np.savez_compressed(f"{OI}/strength_ranks.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **K); print("done")
