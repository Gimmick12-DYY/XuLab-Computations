# m88 (SPEC.md): annotate every link, needed filters, support points, chance counts, two ranked lists.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf")
from m80_common import *
from multiprocessing import Pool
O = f"{R}/m88_example_search/out"; TAG = sys.argv[1] if len(sys.argv) > 1 else ""; OO = f"{O}/{TAG}" if TAG else O; os.makedirs(OO, exist_ok=True); FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; F3S = f"{X}/paper_figures/figure3/source_data"
M = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z, OK, T, G = np.nan_to_num(M["Z"]), M["OK"], M["tfs"].astype(str), M["genes"].astype(str); LFC = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]; QV = np.load(f"{R}/m84_redo/out/p_values/p_values.npz", allow_pickle=True)["q_pooled"]
HIT = OK & (np.abs(Z) >= 2.5) & (QV < .1); MOVE = (OK & (np.abs(Z) >= 2.5)).sum(0); ti = {t: k for k, t in enumerate(T)}; gi_ = {g: k for k, g in enumerate(G)}
A = pd.read_csv(f"{O}/links_100kb.tsv.gz", sep="\t") if not TAG else pd.concat([pd.read_csv(f"{O}/links_c15_{x}.tsv.gz", sep="\t").drop(columns="contact_over_typical") for x in ("chip", "own", "impq")]).replace({"source": {"impq": "imputed"}}); B = pd.read_csv(f"{R}/m84_redo/out/own/links.tsv.gz", sep="\t"); B = B[(B.own_promoter == 0) & (B.distance > 1e5) & (B.distance <= 1e6)]; B = B.assign(source="own_long", best_gene=B.share >= B.groupby(["TF", "chrom", "start"]).share.transform("max"))[A.columns]; L = pd.concat([A, B] if not TAG else [A], ignore_index=True); L = L[L.TF.isin(ti) & L.gene.isin(gi_)]; L["i"], L["g"], L["mid"] = L.TF.map(ti), L.gene.map(gi_), (L.start + L.end) // 2; L = L[OK[L.i, L.g]].reset_index(drop=True); print("links", L.source.value_counts().to_dict())
def near(c, m, P):
    o = np.full(len(m), 10 ** 9)
    for ch in np.unique(c):
        if ch not in P: continue
        k = np.flatnonzero(c == ch); a = P[ch]; j = np.searchsorted(a, m[k]); o[k] = np.minimum(np.abs(a[np.clip(j, 0, len(a) - 1)] - m[k]), np.abs(a[np.clip(j - 1, 0, len(a) - 1)] - m[k]))
    return o
def touch(c, s, e, D):  # overlap with intervals c s e
    r = np.zeros(len(c), bool)
    for ch, d in D.groupby("c"):
        m = np.flatnonzero(c == ch)
        if len(m): d = d.sort_values("s"); x, y = d.s.values, np.maximum.accumulate(d.e.values); i = np.searchsorted(x, e[m], "left"); r[m] = (i > 0) & (y[np.maximum(i - 1, 0)] > s[m])
    return r
RS = pd.read_csv(f"{F3S}/refseq_select_tss.tsv.gz", sep="\t"); TSS_ = {c: np.sort(np.r_[RS.tss[RS.chrom == c].values, np.asarray(TSSp)[np.asarray(TSSc).astype(str) == c]]) for c in set(L.chrom)}; rr = RS.drop_duplicates(["gene", "chrom"]).set_index(["gene", "chrom"]).tss; L["refseq_start"] = rr.reindex(pd.MultiIndex.from_arrays([L.gene, L.chrom])).values
c_, s_, e_ = L.chrom.values.astype(str), L.start.values, L.end.values; bed = lambda f: pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2], names=list("cse"), comment="#"); H = pd.read_csv(f"{F3S}/hek293t_chromhmm18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"]).sort_values(["c", "s"]); st = np.full(len(L), "none", object)
for ch, d in H.groupby("c"): k = np.flatnonzero(c_ == ch); j = np.searchsorted(d.s.values, L.mid.values[k], "right") - 1; ok = (j >= 0) & (d.e.values[np.maximum(j, 0)] > L.mid.values[k]); st[k[ok]] = d.st.values[j[ok]]
L["state"] = st; F_ = [("enhancer state", np.isin(st, ["EnhA1", "EnhA2", "EnhG1", "EnhG2", "EnhWk"])), ("ATAC peak", touch(c_, s_, e_, bed(f"{X}/data/HEK293T_ATAC_union3.bed.gz"))), ("over 2 kb from any gene start", near(c_, L.mid.values, TSS_) > 2000), ("over 5 kb from the target", (L.refseq_start - L.mid).abs().values > 5000), ("gene start agrees with RefSeq Select", (L.refseq_start - L.TSS).abs().values <= 5000), ("outside the blacklist", ~touch(c_, s_, e_, bed(f"{X}/tf_complex/ref/hg38-blacklist.v2.bed")))]; k = np.ones(len(L), bool)
for n, m in F_: k &= m; print(n, int(k.sum()))
L = L[k].reset_index(drop=True); L["super_enhancer"] = touch(L.chrom.values.astype(str), L.start.values, L.end.values, bed(f"{X}/results_3d_model/se_sedb/HEK293T_WT_SEdb_SE_02_1951_hg38.bed")) if os.path.exists(f"{X}/results_3d_model/se_sedb/HEK293T_WT_SEdb_SE_02_1951_hg38.bed") else False
LP = pd.concat([pd.read_csv(f"{X}/hic/work_wt293t/loops/peakachu_{r}.loops.0.7.bedpe", sep="\t", header=None, comment="#").iloc[:, [0, 1, 2, 4, 5]].set_axis(["c", "s1", "e1", "s2", "e2"], axis=1) for r in (5000, 10000)]); LC = {c: d[["s1", "e1", "s2", "e2"]].values for c, d in LP.groupby("c")}
def loop(c, s, e, g, w=5000):
    q = LC.get(c)
    if q is None: return False
    a = (s - w < q[:, 1]) & (e + w > q[:, 0]) & (g - w < q[:, 3]) & (g + w >= q[:, 2]); b = (s - w < q[:, 3]) & (e + w > q[:, 2]) & (g - w < q[:, 1]) & (g + w >= q[:, 0]); return bool((a | b).any())
L["loop"] = [loop(*v) for v in zip(L.chrom, L.start, L.end, L.TSS)]; L = L[(L.source != "own_long") | L.loop].reset_index(drop=True); print("after the loop rule for long links", L.source.value_counts().to_dict())
CS = pd.read_csv(f"{O}/chip_summits.tsv.gz", sep="\t"); CT = sorted(CS.TF.unique()); L["has_chip"] = L.TF.isin(CT); L["chip_peak"], L["chip_signal_top_pct"], L["chip_at_promoter"] = False, np.nan, False
for (t, c), ix in L[L.has_chip].groupby(["TF", "chrom"]).groups.items():
    q = CS[(CS.TF == t) & (CS.chrom == c)]; x = q.summit.values
    if not len(x): continue
    d = np.abs(L.mid.values[ix][:, None] - x[None]); w = np.maximum(500, (L.end.values[ix] - L.start.values[ix]) // 2 + 250)[:, None]; m = d <= w; L.loc[ix, "chip_peak"] = m.any(1); L.loc[ix, "chip_signal_top_pct"] = np.where(m, q.signal_top_pct.values[None], 999).min(1); L.loc[ix, "chip_at_promoter"] = (np.abs(L.refseq_start.values[ix][:, None] - x[None]) <= 1000).any(1)
# reads of every TF at every site, own reads in exons
_, _, EX, _ = gtf(); S = L[["chrom", "start", "end"]].drop_duplicates().reset_index(drop=True); S["sid"] = range(len(S)); L = L.merge(S, on=["chrom", "start", "end"]); EXM = {}
for c, d in EX.groupby("c"):
    d = d.sort_values("s"); m = np.maximum.accumulate(d.e.values); z = np.flatnonzero(np.r_[True, d.s.values[1:] > m[:-1]]); EXM[c] = (d.s.values[z], m[np.r_[z[1:] - 1, len(m) - 1]])
def count_(t):
    F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); p = np.where(F.st.values == "+", F.s.values, F.e.values - 1); fc = F.c.astype(str).values; o = np.zeros((2, len(S)), np.int64)
    for ch in S.chrom.unique():
        m = np.flatnonzero(S.chrom.values == ch); x = np.sort(p[fc == ch]); a, b = EXM.get(ch, (np.zeros(0), np.zeros(0))); j = np.searchsorted(a, x, "right") - 1; ex = x[(j >= 0) & (b[np.maximum(j, 0)] > x)] if len(a) else x[:0]
        for r_, y in ((0, x), (1, ex)): o[r_, m] = np.searchsorted(y, S.end.values[m], "left") - np.searchsorted(y, S.start.values[m], "left")
    return o, len(F)
with Pool(20) as p: C_ = p.map(count_, TFS79, chunksize=1)
N, NX, TOT = np.array([x[0][0] for x in C_]), np.array([x[0][1] for x in C_]), np.array([x[1] for x in C_]); RPM = N / TOT[:, None] * 1e6; a = L.TF.map({t: k for k, t in enumerate(TFS79)}).values; sid = L.sid.values; L["own_reads"] = N[a, sid]; L["reads_in_exon"] = (NX[a, sid] / np.maximum(N[a, sid], 1)).round(2); L["own_rpm"] = RPM[a, sid].round(2); L["other_rpm"] = np.array([np.median(np.delete(RPM[:, s], q)) for s, q in zip(sid, a)]).round(2); L["rank_of_79"] = [(RPM[:, s] > RPM[q, s]).sum() + 1 for s, q in zip(sid, a)]; L["TFs_with_5_reads"] = (N[:, sid] >= 5).sum(0)
L = L[(L.reads_in_exon < .5) & ((L.source != "chip") | (L.own_reads >= 5))].reset_index(drop=True); print("under half exonic, 5 own reads for ChIP sites", L.source.value_counts().to_dict())
PK = {t: peaks(t) for t in L.TF.unique()}; L["own_peak_at_promoter"] = False; L["edge"] = False
ME = pd.read_csv(f"{R}/m87_locus_examples/out/edges_same_TF.tsv.gz", sep="\t")
for t, ix in L.groupby("TF").groups.items():
    P = PK[t]; E = edges(t); m_ = ME[ME.TF == t]; m_ = pd.DataFrame({"c": m_.c, "m1": (m_.s1 + m_.e1) // 2, "m2": (m_.s2 + m_.e2) // 2}); m_[["m1", "m2"]] = np.sort(m_[["m1", "m2"]].values, 1); E = pd.concat([E[["c", "m1", "m2"]] if E is not None else m_[:0], m_]); PC = {c: np.sort(d.p.values) for c, d in P.groupby("c")} if len(P) else {}; L.loc[ix, "own_peak_at_promoter"] = near(L.chrom.values[ix], L.refseq_start.values[ix], PC) <= 1000; EC = {c: d[["m1", "m2"]].values for c, d in E.groupby("c")}; r = []
    for c, m, g in zip(L.chrom.values[ix], L.mid.values[ix], L.TSS.values[ix]): q = EC.get(c); r.append(False if q is None else bool(((np.abs(q[:, 0] - min(m, g)) <= 5000) & (np.abs(q[:, 1] - max(m, g)) <= 5000)).any()))
    L.loc[ix, "edge"] = r
L["z"], L["q"], L["fold_change"], L["knockdowns_moving_gene"], L["hit"] = Z[L.i, L.g], QV[L.i, L.g], 2 ** LFC[L.i, L.g], MOVE[L.g], HIT[L.i, L.g]
L["clear_own"] = (L.own_reads >= 10) & (L.own_rpm >= 2 * L.other_rpm); L["specific"] = L.knockdowns_moving_gene <= 5; L["strong"] = (L.fold_change <= 1 / 1.15) | (L.fold_change >= 1.15); L["points"] = L.chip_peak.astype(int) + L.loop + L.edge + L.clear_own + L.best_gene.astype(bool) + ~L.own_peak_at_promoter + L.specific + L.strong
L["from_own_peak"] = L.source != "chip"; L.drop(columns=["i", "g", "sid"]).to_csv(f"{OO}/annotated_links.tsv.gz", sep="\t", index=False); rng = np.random.default_rng(20261219); nt = len(T)
def chance(nm, m):
    q = L[m].drop_duplicates(["i", "g"])
    if not len(q): print("@@CHANCE", nm, 0); return
    o = int(q.hit.sum()); nu = []
    for _ in range(1000): p = rng.permutation(nt)[q.i]; k = OK[p, q.g]; nu.append(HIT[p, q.g].sum() / max(k.sum(), 1) * len(q))
    print(f"@@CHANCE {nm} | pairs {len(q)} | respond {o} | exchanged {np.mean(nu):.1f} ({np.percentile(nu, 2.5):.0f} to {np.percentile(nu, 97.5):.0f}) | p {(1 + (np.array(nu) >= o).sum()) / 1001:.3f}", flush=True)
own = L.from_own_peak
if TAG: chance("imputed sites", L.source == "imputed"); chance("own raw peaks", L.source == "own")
for nm, m in (("own peaks, all", own), ("own, TFs with ChIP-seq, ChIP peak at the site", own & L.chip_peak), ("own, TFs with ChIP-seq, no ChIP peak", own & L.has_chip & ~L.chip_peak), ("ChIP peak with 5 own reads", L.chip_peak), ("ChIP peak and clear own reads", L.chip_peak & L.clear_own), ("loop", own & L.loop), ("edge", own & L.edge), ("loop and edge", own & L.loop & L.edge), ("clear own reads", own & L.clear_own), ("best gene of the site", own & L.best_gene.astype(bool)), ("without E4F1", own & (L.TF != "E4F1"))): chance(nm, m)
C = L[L.hit].copy(); C["az"] = C.z.abs(); C = C.sort_values(["points", "az", "own_reads"], ascending=False); C = C.drop_duplicates(["TF", "gene"]).reset_index(drop=True); C["rank"] = C.index + 1; C.to_csv(f"{OO}/examples_all.tsv", sep="\t", index=False); print("examples", len(C), "TFs", C.TF.nunique(), C.TF.value_counts().to_dict()); print(C.points.value_counts().sort_index(ascending=False).to_dict())
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 500); v = ["rank", "points", "TF", "gene", "source", "chrom", "mid", "TSS", "distance", "state", "super_enhancer", "share", "own_reads", "own_rpm", "other_rpm", "rank_of_79", "chip_peak", "chip_signal_top_pct", "chip_at_promoter", "loop", "edge", "best_gene", "own_peak_at_promoter", "fold_change", "z", "q", "knockdowns_moving_gene"]; print(C[v].head(70).round(3).to_string(index=False)); print("with ChIP-seq peak"); print(C[C.chip_peak][v].head(60).round(3).to_string(index=False)); print("not E4F1"); print(C[C.TF != "E4F1"][v].head(60).round(3).to_string(index=False))
D = L[L.hit].copy(); D["site"] = D.chrom + ":" + (D.mid // 2000).astype(str); W = D.groupby(["gene"]).agg(TFs=("TF", "nunique"), sites=("site", "nunique"), who=("TF", lambda x: ",".join(sorted(set(x)))), moves=("knockdowns_moving_gene", "first")); W2 = D.groupby(["gene", "site"]).agg(TFs=("TF", "nunique"), who=("TF", lambda x: ",".join(sorted(set(x)))), moves=("knockdowns_moving_gene", "first"), distance=("distance", "median"), fc=("fold_change", lambda x: ",".join(f"{y:.2f}" for y in x))).reset_index(); print("same enhancer, several TFs"); print(W2[W2.TFs >= 2].sort_values(["TFs", "moves"], ascending=[False, True]).head(40).to_string(index=False)); print("same gene, several TFs"); print(W[W.TFs >= 2].sort_values(["TFs", "moves"], ascending=[False, True]).head(40).to_string()); W2[W2.TFs >= 2].to_csv(f"{OO}/shared_enhancers.tsv", sep="\t", index=False); print("done")
