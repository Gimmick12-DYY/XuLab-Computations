# m84 (SPEC.md, "Sites called against the other TFs"), step 2: sites per TF, overlap with the ChIP-seq peaks of 19 TFs, and strength lists from the sites only, with own reads or every site equal.
b_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sites_build.py").read(); exec(b_[:b_.index("def listP(")]); OP = f"{R}/m84_redo/out/pool_sites"; KD = {"lab": lambda t: f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", "none": lambda t: f"{OP}/peaks/none/{t}.narrowPeak", "pool": lambda t: f"{OP}/peaks/pool/{t}.narrowPeak"}
def rd(k, t):
    f = KD[k](t)
    if k != "lab": assert os.path.exists(f), f
    if not os.path.exists(f) or not os.path.getsize(f): return np.array([], str), np.array([], np.int64), (np.array([], str), np.array([], np.int64), np.array([], np.int64))
    P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 8, 9]); P = P[(P[8] >= -np.log10(.05)) & P[0].astype(str).isin(CHS)]; I = P[[0, 1, 2]].drop_duplicates(); return P[0].values.astype(str), (P[1] + P[9]).values.astype(np.int64), (I[0].values.astype(str), I[1].values, I[2].values)
def job(t):
    i = TFS.index(t); X, n = ends(f"{FR}/TF.{t}.bed.gz"); o, q, IV = {}, dict(TF=t, reads=n), {}
    for k in KD:
        c, p, I = rd(k, t); IV[k] = I; q[f"{k}_peaks"] = len(I[0]); q[f"{k}_summits"] = len(c)
        if k == "none": continue
        E = el(c, p); pk = has(E, c, p); r = np.where(pk, cnt(X, E["c"], E["s"], E["e"]), 0); q[f"{k}_elements"] = int(pk.sum()); q[f"{k}_median_reads"] = float(np.median(r[pk])) if pk.any() else np.nan; q[f"{k}_reads_in_sites_pct"] = 100 * r.sum() / n
        for a, v in (("own", r.astype(float)), ("equal", pk.astype(float))): o[f"{k}|{a}"] = listA(E, v, i); q[f"{k}_{a}_genes"] = int(o[f"{k}|{a}"].sum())
    q["pool_peaks_in_lab_peaks_pct"] = 100 * frac(IV["pool"], IV["lab"]) if len(IV["pool"][0]) and len(IV["lab"][0]) else np.nan; print(q, flush=True); return t, o, q, IV
if __name__ == "__main__":
    setup(); PKS = {t: union(source(t)[0]) for t in CT}
    with Pool(min(NC, 6)) as p: RS = p.map(job, TFS, chunksize=1)
    o = {k: np.zeros((len(TFS), nG), bool) for k in RS[0][1]}
    for t, m, _, _ in RS:
        for k in m: o[k][TFS.index(t)] = m[k]
    np.savez_compressed(f"{OP}/lists.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), **o); pd.DataFrame([x[2] for x in RS]).to_csv(f"{OP}/sites.tsv", sep="\t", index=False); IV = {x[0]: x[3] for x in RS}; rows = []
    for k in KD:
        fr = lambda a, b: 100 * frac(a, b) if len(a[0]) and len(b[0]) else np.nan
        A = np.array([[fr(IV[t][k], PKS[u]) for u in CT] for t in CT]); B = np.array([[fr(PKS[t], IV[u][k]) if len(IV[u][k][0]) else 0. for u in CT] for t in CT])
        for j, t in enumerate(CT): m = np.arange(19) != j; rows.append(dict(calls=k, TF=t, sites=len(IV[t][k][0]), chip_peaks=len(PKS[t][0]), sites_in_own_chip_pct=A[j, j], sites_in_other_chip_median_pct=np.nanmedian(A[j, m]) if np.isfinite(A[j, m]).any() else np.nan, other_TFs_sites_in_this_chip_median_pct=np.nanmedian(A[m, j]), rank_among_19_TFs_sites=1 + int((A[m, j] > A[j, j]).sum()) if np.isfinite(A[j, j]) else np.nan, chip_peaks_in_own_sites_pct=B[j, j], chip_peaks_in_other_TFs_sites_median_pct=np.median(B[j, m])))
    pd.DataFrame(rows).to_csv(f"{OP}/overlap.tsv", sep="\t", index=False); print("done")
