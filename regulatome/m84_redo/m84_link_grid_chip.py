# m84 (SPEC.md, "Choosing the link cutoffs on the ChIP-seq control"), step 1: ChIP-seq gene lists over share, distance and peak signal floor; the floor removes the same share of elements as 10 and 20 reads remove from ours.
b_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_why_links_build.py").read(); exec(b_[:b_.index('if __name__ == "__main__":')]); FL = (5, 10, 20); CG = list(itertools.product(SHR, DST, range(3)))
def frac_(t):  # share of the usable own elements (5 reads or more) below 10 and 20 reads
    f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; c, p = np.array([], str), np.array([], np.int64)
    if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 8, 9]); P = P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
    E = elements(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); r = cnt(X, E["c"], E["s"], E["e"]); r = r[r >= 5]; return t, len(r), [float((r < f_).mean()) if len(r) else np.nan for f_ in FL]
def chip_(a):
    t, Q = a; i = TFS.index(t); fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; c = np.concatenate([x[0] for x in S]); p = np.concatenate([x[1] for x in S]); E = el(c, p); act = peak_activity(E, S); sh = share(E, act, np.ones(len(act))); v = act[act > 0]; cut = [0.] + [float(np.quantile(v, q)) for q in Q[1:]]; G = np.zeros((len(CG), nG), bool)
    for j, (a_, b_, k_) in enumerate(CG): k = E["keep"] & (sh >= a_) & (act[E["el"]] > 0) & (act[E["el"]] >= cut[k_]) & (E["d"] <= b_); G[j, E["g"][k]] = True
    print(t, flush=True); return t, G & OK[i], dict(TF=t, peak_elements=len(v), **{f"kept_floor_{FL[k]}": int((v >= cut[k]).sum()) for k in range(3)}, **{f"signal_floor_{FL[k]}": cut[k] for k in range(3)})
if __name__ == "__main__":
    setup()
    with Pool(min(NC, 6)) as p: FQ = p.map(frac_, TFS, chunksize=1)
    D = pd.DataFrame([dict(TF=t, usable=n, below_10=q[1], below_20=q[2]) for t, n, q in FQ]); D.to_csv(f"{OD}/own_read_fractions.tsv", sep="\t", index=False); d = D[D.usable >= 50]; Q = [0., float(d.below_10.median()), float(d.below_20.median())]; print("@@QUANTILES", len(d), "TFs", Q, flush=True)
    with Pool(min(NC, 6)) as p: RS = p.map(chip_, [(t, Q) for t in CT], chunksize=1)
    M = np.zeros((len(CG), len(TFS), nG), bool)
    for t, G, q in RS: M[:, TFS.index(t)] = G
    z = np.load(f"{R}/m84_redo/out/list_rule_C_all_links/chip_seq_lists.npz", allow_pickle=True)["M"]; assert (M[CG.index((.02, np.inf, 0))] == z).all(); print("@@CHECK current setting equals rule C, ChIP-seq")
    np.savez_compressed(f"{OD}/grid_chip.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), G=np.packbits(M, axis=2), grid=np.array([[a, b, FL[k]] for a, b, k in CG], float), quantiles=np.array(Q)); C = pd.DataFrame([x[2] for x in RS]); C.to_csv(f"{OD}/chip_floors.tsv", sep="\t", index=False); print(C.round(3).to_string()); print("done")
