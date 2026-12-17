# m87 (SPEC.md): screen for one TF's own peak at an enhancer, ABC link to a gene start, and a response of that gene to the TF's knockdown.
import sys; sys.argv = ["x"]; _f = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_edge_multiplicity.py"; _s = open(_f).read(); exec(_s[:_s.index('\nif __name__ == "__main__":')])
import gzip
OUT = f"{R}/m87_locus_examples/out"; os.makedirs(OUT, exist_ok=True); F3S = f"{R}/../paper_figures/figure3/source_data"
M = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z, OK, T, G = M["Z"], M["OK"], M["tfs"].astype(str), M["genes"].astype(str)
LFC = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]; PV = np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True); assert (PV["tfs"].astype(str) == T).all() and (PV["genes"].astype(str) == G).all()
HIT = OK & (np.abs(np.nan_to_num(Z)) >= 2.5); gi = {g: k for k, g in enumerate(G)}; ti = {t: k for k, t in enumerate(T)}
L = pd.read_csv(f"{R}/m84_redo/out/own/links.tsv.gz", sep="\t"); L = L[(L.own_promoter == 0) & L.TF.isin(T) & L.gene.isin(gi)].copy(); L["i"] = L.TF.map(ti); L["g"] = L.gene.map(gi); L["mid"] = (L.start + L.end) // 2; L = L[OK[L.i, L.g]]; print("links to a distal element, tested genes", len(L))
RS = pd.read_csv(f"{F3S}/refseq_select_tss.tsv.gz", sep="\t"); allT = {c: np.sort(np.r_[RS.tss[RS.chrom == c].values, tp[:n][cc[:n] == c], GA.tss[GA.chr == c].values]) for c in set(cc[:n])}
def near(c, m):
    out = np.full(len(m), 10 ** 9)
    for ch in np.unique(c): k = c == ch; a = allT[ch]; j = np.searchsorted(a, m[k]); out[k] = np.minimum(np.abs(a[np.clip(j, 0, len(a) - 1)] - m[k]), np.abs(a[np.clip(j - 1, 0, len(a) - 1)] - m[k]))
    return out
L["any_start"] = near(L.chrom.values, L.mid.values); L = L[L.any_start > 5000]; print("over 5 kb from any gene start", len(L))
r_ = RS.drop_duplicates(["gene", "chrom"]).set_index(["gene", "chrom"]); q = r_.reindex(pd.MultiIndex.from_arrays([L.gene, L.chrom])); L["refseq_start"] = q.tss.values; L["strand"] = q.strand.values; L = L[(L.refseq_start - L.TSS).abs() <= 5000]; print("gene start agrees with RefSeq Select", len(L))
H_ = pd.read_csv(f"{F3S}/hek293t_chromhmm18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"]).sort_values(["c", "s"]); st = np.full(len(L), "none", object)
for ch, d in H_.groupby("c"): k = np.flatnonzero(L.chrom.values == ch); j = np.searchsorted(d.s.values, L.mid.values[k], "right") - 1; ok = (j >= 0) & (d.e.values[np.maximum(j, 0)] > L.mid.values[k]); st[k[ok]] = d.st.values[j[ok]]
L["state"] = st; L = L[L.state.isin(["EnhA1", "EnhA2", "EnhG1", "EnhG2", "EnhWk"])]; print("enhancer state", len(L))
B = pd.read_csv(f"{R}/../tf_complex/ref/hg38-blacklist.v2.bed", sep="\t", header=None, usecols=[0, 1, 2]); B.columns = list("cse"); L = L[~ov((L.chrom.values.astype(str), L.start.values, L.end.values), (B.c.values.astype(str), B.s.values, B.e.values))]; print("outside the blacklist", len(L))
AT = pd.read_csv(f"{R}/../data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2]) if os.path.exists(f"{R}/../data/HEK293T_ATAC_union3.bed.gz") else None
if AT is not None: L["ATAC_peak"] = ov((L.chrom.values.astype(str), L.start.values, L.end.values), tuple(AT[k].values.astype(str) if k == 0 else AT[k].values for k in range(3)))
# reads of every TF at every remaining site
S = L[["chrom", "start", "end"]].drop_duplicates().reset_index(drop=True); S["sid"] = range(len(S)); L = L.merge(S, on=["chrom", "start", "end"]); sc, ss, se_ = S.chrom.values.astype(str), S.start.values, S.end.values
def count_(t):
    F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); pos = np.where(F.st.values == "+", F.s.values, F.e.values - 1); fc = F.c.astype(str).values; o = np.zeros(len(S), np.int64)
    for ch in np.unique(sc): m = sc == ch; z = np.sort(pos[fc == ch]); o[m] = np.searchsorted(z, se_[m], "left") - np.searchsorted(z, ss[m], "left")
    return o, len(F)
with Pool(NC) as p: C_ = p.map(count_, P79, chunksize=1)
CT = np.array([x[0] for x in C_]); NR = np.array([x[1] for x in C_]); RPM = CT / NR[:, None] * 1e6; a_ = L.TF.map({t: k for k, t in enumerate(P79)}).values; same = CT[a_, L.sid.values]; print("own reads, recount equal to the table", (same == L.own_reads.values).mean())
L["own_rpm"] = RPM[a_, L.sid.values]; L["other_rpm"] = [np.median(np.delete(RPM[:, s], a)) for s, a in zip(L.sid.values, a_)]; L["over_others"] = L.own_rpm / L.other_rpm.clip(lower=.05); L["rank_of_79"] = [(RPM[:, s] > RPM[a, s]).sum() + 1 for s, a in zip(L.sid.values, a_)]
L = L[(L.own_reads >= 10) & (L.over_others >= 2)].reset_index(drop=True); print("clear own binding", len(L), "TFs", L.TF.nunique())
# same-TF edges of any support (edges() without the loop filter), loop flag kept beside
def edges_all(t):
    cl = [str(x).split(";") for x in pd.read_csv(inp[t], sep="\t", usecols=["regions"]).regions]; X = np.array(sorted({x for c in cl for x in c})); rc, rs, re_ = reg(X); k = np.isin(rc, CHS); X, rc, rs, re_ = X[k], rc[k], rs[k], re_[k]; ix = {x: i for i, x in enumerate(X)}; mid = (rs + re_) // 2; P = set()
    for c in cl: v = sorted(ix[x] for x in c if x in ix); P.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)) if rc[v[x]] == rc[v[y]])
    P = np.array(sorted(P), np.int64).reshape(-1, 2)
    if len(P): P = P[np.abs(mid[P[:, 0]] - mid[P[:, 1]]) > 25000]
    if not len(P): return t, None
    lo = onloop(anchors(rc, rs, re_), P[:, 0], P[:, 1]); i, j = P.T; return t, pd.DataFrame(dict(TF=t, c=rc[i], s1=rs[i], e1=re_[i], s2=rs[j], e2=re_[j], loop=lo))
if __name__ == "__main__":
    TT = [t for t in T if t in inp and os.path.exists(inp[t])]
    with Pool(NC) as p: ED = dict(p.imap_unordered(edges_all, TT, chunksize=1))
    pd.concat([x for x in ED.values() if x is not None]).to_csv(f"{OUT}/edges_same_TF.tsv.gz", sep="\t", index=False); print("TFs with edges", sum(x is not None for x in ED.values()))
    ed, el = np.zeros(len(L), bool), np.zeros(len(L), bool)
    for t, ix in L.groupby("TF").indices.items():
        E = ED.get(t)
        if E is None: continue
        for c, e in E.groupby("c"):
            k = ix[L.chrom.values[ix] == c]
            if not len(k): continue
            s, x, g = L.start.values[k][:, None], L.end.values[k][:, None], L.TSS.values[k][:, None]; a, b, c_, d = [e[v].values[None] for v in ("s1", "e1", "s2", "e2")]
            m = ((s < b) & (x > a) & (g < d + W5) & (g + 1 > c_ - W5)) | ((s < d) & (x > c_) & (g < b + W5) & (g + 1 > a - W5)); ed[k] = m.any(1); el[k] = (m & e.loop.values[None]).any(1)
    L["same_TF_edge"], L["edge_on_loop"] = ed, el; dl = np.zeros(len(L), bool)
    for k in range(len(L)):
        c, s, x, g = L.chrom[k], L.start[k], L.end[k], L.TSS[k]; q = LI_[LC == c]; w = 10000; dl[k] = (((s - w < q[:, 1]) & (x + w > q[:, 0]) & (g - w < q[:, 3]) & (g + w > q[:, 2])) | ((s - w < q[:, 3]) & (x + w > q[:, 2]) & (g - w < q[:, 1]) & (g + w > q[:, 0]))).any()
    L["direct_loop"] = dl; L["tier"] = np.where(el, 1, np.where(ed | dl, 2, 3)); L["hit"] = HIT[L.i, L.g]; L["z"] = Z[L.i, L.g]; L["log2FC"] = LFC[L.i, L.g]; L["q"] = PV["q_pooled"][L.i, L.g]; L["knockdowns_moving_gene"] = HIT[:, L.g].sum(0); L["knockdowns_tested"] = OK[:, L.g].sum(0); L["score"] = L.own_reads * L.z.abs()
    L.to_csv(f"{OUT}/eligible_links.tsv.gz", sep="\t", index=False); rng = np.random.default_rng(20261217)
    for nm, m in (("all", np.ones(len(L), bool)), ("same-TF edge", ed), ("same-TF edge on a loop", el), ("direct loop", dl)):
        q = L[m].drop_duplicates(["i", "g"]); o = q.hit.sum(); nu = []
        for _ in range(1000): pm = rng.permutation(len(T)); k = OK[pm[q.i], q.g]; nu.append(HIT[pm[q.i], q.g].sum() / max(k.sum(), 1) * len(q))
        print(f"@@CHANCE {nm}: TF-gene pairs {len(q)}, respond {o}, chance {np.mean(nu):.1f} ({np.percentile(nu, 2.5):.0f}-{np.percentile(nu, 97.5):.0f}), p {(1 + (np.array(nu) >= o).sum()) / 1001:.3f}")
    C = L[L.hit].sort_values(["own_reads"], ascending=False).drop_duplicates(["TF", "gene"]).sort_values(["tier", "score"], ascending=[True, False]).reset_index(drop=True); C.insert(0, "rank", range(1, len(C) + 1)); C.to_csv(f"{OUT}/candidates.tsv", sep="\t", index=False); print("candidates", len(C), C.tier.value_counts().to_dict()); pd.set_option("display.width", 300); pd.set_option("display.max_columns", 60); print(C.head(40)[["rank", "tier", "TF", "gene", "chrom", "mid", "TSS", "refseq_start", "distance", "state", "ATAC_peak", "share", "own_reads", "over_others", "rank_of_79", "same_TF_edge", "edge_on_loop", "direct_loop", "z", "log2FC", "q", "knockdowns_moving_gene"]].round(3).to_string(index=False)); print("done")
