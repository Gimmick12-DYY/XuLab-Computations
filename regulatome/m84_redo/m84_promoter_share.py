# m84 (SPEC.md, "Added: how much of the own-peak links comes from promoter peaks"): link classes, sharing of promoter peaks between TFs, reads on promoter peaks.
src_p = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_peak_regions_100kb.py").read(); exec(src_p[:src_p.index("def one(a_):")]); DN = {"100 kb": "100kb", "500 kb": "500kb", "2 Mb": "2mb"}
def merged(c, p):
    mc, ms, me = [np.array([], str)], [np.array([], np.int64)], [np.array([], np.int64)]
    for ch in CHS:
        x = np.sort(np.maximum(np.asarray(p, np.int64)[c == ch] - 250, 0))
        if len(x): i = np.flatnonzero(np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]]); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    return tuple(map(np.concatenate, (mc, ms, me)))
def onp(c, s, e):
    pe = np.zeros(len(c), bool)
    for ch in CHS: m = np.flatnonzero(c == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, e[m], "left") > np.searchsorted(x + 500, s[m], "right")
    return pe
def reg(a_):
    t, src = a_; c, p = np.array([], str), np.array([], np.int64)
    if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; c, p = np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])
    else:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 7, 8, 9]); P = P[(P[7] > 5) & (P[8] > 2)] if src == "std" else P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
    m = merged(np.asarray(c).astype(str), p); pe = onp(*m); rd = None
    if src != "chip" and len(pe): X, n = ends(f"{FR}/TF.{t}.bed.gz"); k = cnt(X, *m); rd = (int(k.sum()), int(k[pe].sum()), int(n))
    return t, src, m, pe, rd
def sharing(R_):  # R_: list of (chrom, start, end, on promoter) per TF
    R_ = [r for r in R_ if len(r[0])]; out = {}
    for nm in ("promoters", "sites outside promoters"):
        N = []
        for ch in CHS:
            if nm == "promoters": w = np.unique(PS[PC == ch])
            else:
                mid = np.sort(np.concatenate([((s + e) // 2)[(c == ch) & ~pe] for c, s, e, pe in R_])); w = []; last = -10**9
                for x in np.unique(mid):
                    if x >= last + 500: w.append(x); last = x
                w = np.array(w, np.int64)
            n = np.zeros(len(w), int)
            for c, s, e, pe in R_: k = (c == ch) & (pe if nm == "promoters" else ~pe); s_, e_ = np.sort(s[k]), np.sort(e[k]); n += (np.searchsorted(s_, w + 500, "left") > np.searchsorted(e_, w, "right"))
            N.append(n[n > 0])
        N = np.concatenate(N); T = len(R_); out[nm] = dict(TFs_with_peaks=T, places_with_a_peak=len(N), median_TFs=np.median(N), median_TFs_pct=100 * np.median(N) / T, in_one_TF_pct=100 * (N == 1).mean(), in_half_of_TFs_pct=100 * (N >= T / 2).mean(), in_90pct_of_TFs_pct=100 * (N >= .9 * T).mean())
    return out
if __name__ == "__main__":
    setup(); L1 = []
    for dn, fn in DN.items():
        l = pd.read_csv(f"{OB}/links_peak_regions_{fn}.tsv.gz", sep="\t"); l = l[l.activity == "x H3K27ac"].sort_values(["share", "distance"], ascending=[False, True]); q = pd.read_excel(f"{OB}/links_from_own_peaks_{fn}.xlsx", sheet_name="per_TF"); q = q[(q.activity == "x H3K27ac") & (q.linked_genes > 0)].set_index(["TF", "binding"]).linked_genes
        z = l.groupby(["TF", "binding", "gene"], sort=False).own_promoter.agg(["first", "any", "all"]).reset_index(); o = z.groupby(["TF", "binding"]).agg(linked_genes=("gene", "size"), best_link_own_promoter=("first", "sum"), only_own_promoter=("all", "sum"), a=("any", "sum")); o["only_other_sites"] = o.linked_genes - o.a; o["both"] = o.a - o.only_own_promoter; assert (o.linked_genes.sort_index() == q.sort_index()).all(); L1.append(o.drop(columns="a").reset_index().assign(distance=dn))
    A = pd.concat(L1 + [pd.read_csv(f"{OB}/promoter_links_imputed.tsv", sep="\t")]); A = A[A.linked_genes > 0].copy(); A["genes_without_own_promoter_links"] = A.only_other_sites + A.both
    for c in ("best_link_own_promoter", "only_own_promoter", "only_other_sites", "both"): A[c + "_pct"] = 100 * A[c] / A.linked_genes
    print("list sizes equal the saved ones"); BN = list(SN.values()) + ["imputed unmasked, current sites", "imputed unmasked, p 1e-5 and q 1e-2"]
    with Pool(min(NC, 12)) as p: RG = p.map(reg, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std") for t in TFS], chunksize=1)
    B = np.load(f"{OB}/imputed_site_bins.npz", allow_pickle=True); BC, BS = B["BC"].astype(str), B["BS"]; pb = onp(BC, BS, BS + 1000); SH = []; RR = {BN[0]: [(*m, pe) for t, s, m, pe, _ in RG if s == "chip"], BN[1]: [(*m, pe) for t, s, m, pe, _ in RG if s == "own"], BN[2]: [(*m, pe) for t, s, m, pe, _ in RG if s == "std"]}
    for k, b in (("imp", BN[3]), ("impstd", BN[4])): RR[b] = [(BC[v], BS[v], BS[v] + 1000, pb[v]) for v in (B[f] for f in B.files if f.startswith(k + "|"))]
    for b in BN:
        for nm, v in sharing(RR[b]).items(): SH.append(dict(binding=b, places=nm, **v))
    SH = pd.DataFrame(SH); RD = pd.DataFrame([dict(TF=t, binding=SN[s], regions=len(pe), regions_on_promoters=int(pe.sum()), regions_on_promoters_pct=100 * pe.mean(), reads_in_peaks=r[0], reads_in_promoter_peaks=r[1], reads_on_promoter_peaks_pct=100 * r[1] / max(r[0], 1), reads_in_peaks_pct_of_all=100 * r[0] / r[2]) for t, s, m, pe, r in RG if r is not None])
    rg = lambda x: f"{x.median():.1f} ({x.min():.1f}-{x.max():.1f})"; P = []
    for b in BN:
        for g, ts in (("19 ChIP TFs", CT), ("all TFs", TFS)):
            if b == BN[0] and g == "all TFs": continue
            for dn in DN: z = A[(A.binding == b) & (A.distance == dn) & A.TF.isin(ts)]; P.append(dict(TFs=g, binding=b, distance=dn, n_TFs=len(z), **{c: rg(z[c + "_pct"]) for c in ("best_link_own_promoter", "only_own_promoter", "only_other_sites", "both")}, linked_genes=z.linked_genes.median(), genes_without_own_promoter_links=z.genes_without_own_promoter_links.median()))
    P = pd.DataFrame(P); RS = RD[RD.reads_in_peaks > 0].groupby("binding").agg(TFs=("TF", "size"), reads_on_promoter_peaks=("reads_on_promoter_peaks_pct", rg), regions_on_promoters=("regions_on_promoters_pct", rg)).reset_index()
    for f, d in (("promoter_links_pooled", P), ("promoter_links_per_TF", A), ("promoter_peaks_shared", SH), ("promoter_reads", RD)): d.to_csv(f"{OB}/{f}.tsv", sep="\t", index=False)
    print("@@C1"); print(P.to_csv(sep="|", index=False)); print("@@C2"); print(SH.round(1).to_csv(sep="|", index=False)); print("@@C3"); print(RS.to_csv(sep="|", index=False)); print("@@PERTF"); print(A[A.TF.isin(CT) & (A.distance == "100 kb")][["TF", "binding", "linked_genes", "best_link_own_promoter_pct", "only_own_promoter_pct", "only_other_sites_pct", "both_pct", "genes_without_own_promoter_links"]].round(1).to_csv(sep="|", index=False)); print(RD[RD.TF.isin(CT)][["TF", "binding", "regions_on_promoters_pct", "reads_on_promoter_peaks_pct"]].round(1).to_csv(sep="|", index=False)); print("done")
