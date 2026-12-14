# m81 amendment 8 (SPEC.md): do the ABC links support the coordinated-binding edges of the Figure 3 clusters and hubs?
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m38_link_rules/m38.py").read(); exec(s[:s.index("T25 = pd.read_csv")])  # UG, EL, Le, Lg, Ls, elem_of, V, TSSc, TSSp
O = f"{R}/m81_tf_abc/out"; C = f"{R}/../cobinding/results/ourrun_k50_clique_hubs_blacklist_removed"; P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]; inp = pd.read_csv(f"{C}/inputs.tsv", sep="\t", header=None); inp = dict(zip(inp[0], inp[1])); n = len(UG); print("TFs with a clique file", len(inp))
if "CTCF" in inp and not os.path.exists(inp["CTCF"]): print("missing CTCF file")
def reg(v): q = pd.Series(list(v)).str.extract(r"^(.+):(\d+)-(\d+)$"); return q[0].values.astype(str), q[1].values.astype(np.int64), q[2].values.astype(np.int64)
def ov(a, b):  # which intervals of a touch any of b (b merged per chromosome)
    r = np.zeros(len(a[0]), bool)
    for ch in np.unique(b[0]):
        m = np.flatnonzero(a[0] == ch); k = b[0] == ch
        if not len(m): continue
        bs, be = b[1][k], b[2][k]; o = np.argsort(bs, kind="stable"); bs, be = bs[o], np.maximum.accumulate(be[o]); i = np.searchsorted(bs, a[2][m], "left"); r[m] = (i > 0) & (be[np.maximum(i - 1, 0)] > a[1][m])
    return r
EC, ES, EE = EL.chr.values.astype(str), EL.start.values.astype(np.int64), EL.end.values.astype(np.int64); cc = TSSc.astype(str); tp = TSSp.astype(np.int64); D = np.load(f"{O}/tf_abc.npz", allow_pickle=True); L1 = np.load(f"{R}/m77_tf_specific_model/out/panel_features.npz", allow_pickle=True)["L"].astype(bool);
from scipy import sparse as sp; from multiprocessing import Pool
W0, W1 = 430000, 1950000; SE = (1248039, 1254347); PAN = "SOX4 NFYA MBD3 E4F1 ZNF507 MLX NME2 DR1 GLYR1 MTF2".split(); SETN = ["Own reads, own peaks", "Own reads, ATAC elements", "Current ABC links"]
def cur(t, a, pc, ps):
    b = np.zeros(len(EL), bool); e = elem_of(pc, ps) if len(pc) else np.array([], int); b[e[e >= 0]] = True; k = b[Le] & (Lg < n); g1, e1, p1 = Lg[k], Le[k], Ls[k].astype(bool); G2, Q2 = [], []
    for ch in np.unique(pc): j = np.flatnonzero(cc == ch); j = j[np.argsort(tp[j], kind="stable")]; m = np.flatnonzero(pc == ch); lo, hi = np.searchsorted(tp[j], ps[m] - 10000), np.searchsorted(tp[j], ps[m] + 10000, "right"); [(G2.extend(j[x:y]), Q2.extend([z] * (y - x))) for z, x, y in zip(m, lo, hi)]
    G2, Q2 = np.array(G2, int), np.array(Q2, int); s0 = set(zip(g1.tolist(), e1.tolist())); new = np.array([(u, v) not in s0 for u, v in zip(G2.tolist(), e[Q2].tolist())], bool) if len(G2) else np.zeros(0, bool); G2, Q2 = G2[new], Q2[new]; g = np.r_[g1, G2]; st_ = np.r_[ES[e1], ps[Q2] - 250]; en_ = np.r_[EE[e1], ps[Q2] + 250]; pr = np.r_[p1, np.zeros(len(G2), bool)]; ok = g < len(L1[a]); g, st_, en_, pr = g[ok], st_[ok], en_[ok], pr[ok]
    assert (np.bincount(g, minlength=n)[:n] > 0).__xor__(L1[a][:n]).sum() == 0, t
    return g, st_, en_, pr
FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; HD = f"{R}/m2c_abc_canonical/inputs/hic5kb_fixed"; NC = int(os.environ.get("SLURM_CPUS_PER_TASK", 4)); CHS = sorted(set(cc[:n])); CI = {c: i for i, c in enumerate(CHS)}; BIG = 400000000; NM = 10; DN = "dn" in sys.argv; FINE = DN or "reads" in sys.argv; BEST = str(np.load(f"{O}/eval_dn.npz", allow_pickle=True)["best"]) if "best" in sys.argv else "E-dn sub A-dn"; OWN = BEST.endswith("A-ownxdn"); SX = "_dnbest" if "best" in sys.argv else "_dn" if DN else "_reads" if FINE else ""; SETN = [f"Best denoised ({BEST})" if "best" in sys.argv else "Denoised ATAC, current rule", "Own reads x denoised ATAC", "Current ABC links"] if DN else SETN
GA = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "tss"]); GA = GA[GA.chr.isin(CHS)]; H = pd.read_csv(f"{C}/hub_regions.tsv", sep="\t"); HR = reg(H.hub_region); HTF = [set(t.split(",")) for t in H.tfs]
SEE = pd.read_csv(f"{R}/../paper_figures/figure3/source_data/se_hub_edges.tsv", sep="\t", dtype={"a": str, "b": str}); SEK = {(t,) + tuple(sorted((q.a, q.b))): k for k, q in enumerate(SEE.itertuples()) for t in q.tfs.split(",")}
def join(rc, rs, re_, ec, es, ee):  # all overlaps region x element
    A, B = [], []
    for ch in np.unique(rc):
        i = np.flatnonzero(rc == ch); j = np.flatnonzero(ec == ch)
        if not len(j): continue
        j = j[np.argsort(es[j], kind="stable")]; w = (ee[j] - es[j]).max(); lo, hi = np.searchsorted(es[j], rs[i] - w, "left"), np.searchsorted(es[j], re_[i], "left"); k = hi - lo; a = np.repeat(i, k); b = j[np.repeat(lo - np.r_[0, np.cumsum(k)[:-1]], k) + np.arange(k.sum())]; m = (es[b] < re_[a]) & (ee[b] > rs[a]); A.append(a[m]); B.append(b[m])
    return (np.concatenate(A), np.concatenate(B)) if A else (np.zeros(0, int), np.zeros(0, int))
def inc(a, b, shape): M = sp.csr_matrix((np.ones(len(a), np.int32), (a, b)), shape=shape); M.data[:] = 1; return M
def both(A, i, B, j):  # any common gene between row i of A and row j of B
    out = np.zeros(len(i), bool)
    for k in range(0, len(i), 200000): s_ = slice(k, k + 200000); out[s_] = np.asarray(A[i[s_]].multiply(B[j[s_]]).sum(1)).ravel() > 0
    return out

import gzip
LF = f"{R}/../paper_figures/figure3/source_data/peakachu_"; LPS = []
for r_ in (5000, 10000):
    for l in gzip.open(f"{LF}{r_}.loops.0.7.bedpe.gz", "rt"):
        x = l.split()
        if x[0] == x[3]: LPS.append((x[0], int(x[1]), int(x[2]), int(x[4]), int(x[5])))
LC = np.array([x[0] for x in LPS]); LI_ = np.array([x[1:] for x in LPS], np.int64)
def anchors(rc, rs, re_):  # region x loop, each anchor; regions extended by 30 kb
    N = len(rc); return [inc(*join(rc, rs - 30000, re_ + 30000, LC, LI_[:, k], LI_[:, k + 1]), (N, len(LC))) for k in (0, 2)]
def onloop(A, i, j): return both(A[0], i, A[1], j) | both(A[1], i, A[0], j)

# m81 amendment 10 (SPEC.md): audit of the support calls for the super-enhancer example hub
OF = f"{O}/se_hub_fig"; EDG = pd.read_csv(f"{OF}/edges.tsv", sep="\t", dtype=str); RGN = pd.read_csv(f"{OF}/regions.tsv", sep="\t", dtype={"id": str}, keep_default_na=False)
ra, rb = reg(SEE.reg_a), reg(SEE.reg_b); Aa, Ab = anchors(*ra), anchors(*rb); k = np.arange(len(SEE)); lp = np.zeros(len(SEE), bool)
lp = np.array([((Aa[0][i].multiply(Ab[1][i])).sum() + (Aa[1][i].multiply(Ab[0][i])).sum()) > 0 for i in k]); print("loop rule gives back the Figure 3 column:", int((lp == (SEE.on_loop.values == 1)).sum()), "of", len(SEE))
nd = {}
for q in SEE.itertuples():
    for i, l, c, r in ((q.a, q.label_a, q.cls_a, q.reg_a), (q.b, q.label_b, q.cls_b, q.reg_b)): nd.setdefault(i, (l, c))
mm = [(i, r) for q in SEE.itertuples() for i, r in ((q.a, q.reg_a), (q.b, q.reg_b)) if i != "SE" and sum(map(int, r.split(":")[1].split("-"))) // 2 // 10000 != int(i)]; print("regions whose middle is not in the bin of their id", mm)
gap = lambda a, b, c, d: np.maximum(0, np.maximum(a - d, c - b)); dt = lambda T_, s, e: gap(T_, T_ + 1, s, e); ALN = []
for t in P79:
    z = np.load(f"{O}/links/{t}.E-peak.A-own.npz"); g, s1, e1, sh, rd = [z[x] for x in ("gene", "start", "end", "share", "reads")]; m = (cc[g] == "chr19") & (s1 < W1 + 20000) & (e1 > W0 - 20000); ALN.append(pd.DataFrame(dict(TF=t, gene=g[m], s=s1[m], e=e1[m], share=sh[m], reads=rd[m])))
AL = pd.concat(ALN, ignore_index=True); AL["T"] = tp[AL.gene]; AK = AL[AL.reads >= 5].reset_index(drop=True); print("links in and around the window", len(AL), "with >= 5 reads", len(AK), "smallest share", round(float(AL.share.min()), 4))
GAl = GA[GA.chr == "chr19"].tss.values.astype(np.int64); GN_ = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "name", "tss"]); GN_ = GN_[GN_.chr == "chr19"]; rows = []
H_ = pd.read_csv(f"{HD}/chr19/chr19.KRobserved.gz", sep="\t", header=None); H_ = H_[np.isfinite(H_[2])]; bi, bj = H_[0].values // 5000, H_[1].values // 5000; nb = int(max(bi.max(), bj.max())) + 1; M_ = sp.csr_matrix((H_[2].values, (np.minimum(bi, bj), np.maximum(bi, bj))), shape=(nb, nb)); act = np.unique(np.r_[bi, bj]); u = np.zeros(nb, bool); u[act] = True
def oe(x, y): a, b = sorted((x // 5000, y // 5000)); d = b - a; v = u[:nb - d] & u[d:]; return float(M_[a, b] / (M_.diagonal(d)[v].mean()))
links_of = {}
def at(L, s, e, w=0): return L[(gap(L.s.values, L.e.values, s, e) <= w) & ((L.s.values < e + w) & (L.e.values > s - w))]
for t in sorted({t for x in SEE.tfs for t in x.split(",")}):
    cl = [str(x).split(";") for x in pd.read_csv(inp[t], sep="\t", usecols=["regions"]).regions]; X = np.array(sorted({x for c in cl for x in c if x.startswith("chr19:")})); rc, rs, re_ = reg(X); ix = {x: i for i, x in enumerate(X)}; mid = (rs + re_) // 2
    node = np.where((rs < SE[1]) & (re_ > SE[0]), "SE", np.where((mid > W0) & (mid <= W1), (mid // 10000).astype(str), "")); P = set(); LT = AK[AK.TF == t]
    for c in cl:
        v = sorted(ix[x] for x in c if x in ix); P.update((v[x], v[y]) for x in range(len(v)) for y in range(x + 1, len(v)) if (t,) + tuple(sorted((node[v[x]], node[v[y]]))) in SEK)
    for i, j in sorted(P):
        k = SEK[(t,) + tuple(sorted((node[i], node[j])))]; r = dict(edge=k, TF=t, hic_loop=int(SEE.on_loop[k]), obs_exp=oe(mid[i], mid[j]))
        E_ = []
        for nm, q in (("end1", i), ("end2", j)): d = np.abs(np.clip(GN_.tss.values, rs[q], re_[q]) - GN_.tss.values); w = int(np.argmin(d)); dU = dt(tp[:n][cc[:n] == "chr19"], rs[q], re_[q]).min(); l = at(LT, rs[q], re_[q]); r |= {f"{nm}_id": node[q], f"{nm}_region": X[q], f"{nm}_label": nd[node[q]][0], f"{nm}_class": nd[node[q]][1], f"{nm}_nearest_TSS_bp": int(d[w]), f"{nm}_nearest_gene": GN_.name.values[w], f"{nm}_links": "; ".join(f"{UG[a]} {b:.3f} ({c})" for a, b, c in l.sort_values("share", ascending=False)[["gene", "share", "reads"]].itertuples(index=False))}; E_.append((int(d[w]), int(dU), l, at(LT, rs[q], re_[q], 1000), at(AK, rs[q], re_[q])))
        def lands(a, b, w, col, dist=None):  # link from end a lands within w of end b
            L = E_[a][col]; q = (i, j)[b]; ok = dt(L["T"].values, rs[q], re_[q]) <= w
            return L[ok] if dist is None or E_[a][0] > dist else L[:0]
        e = lambda w, col, dist=None: pd.concat([lands(0, 1, w, col, dist), lands(1, 0, w, col, dist)])
        pn = lambda a, b: set(nd[node[(i, j)[b]]][0].split(" ")[0].split("/")) if nd[node[(i, j)[b]]][1] == "promoter" else set()
        r["R0_EP"] = int(len(e(250, 2, 250)) > 0); r["R1_label"] = int(any(set(UG[E_[a][2].gene.values]) & pn(a, b) for a, b in ((0, 1), (1, 0)))); r["R1_1kb"] = int(len(e(1000, 2, 1000)) > 0); r["R1_2.5kb"] = int(len(e(2500, 2, 2500)) > 0)
        for w, s_ in ((2500, "2.5kb"), (5000, "5kb")): r[f"R2_{s_}"] = int(len(e(w, 2)) > 0); r[f"R3_{s_}"] = int(len(e(w, 4)) > 0)
        r["R4_EP"] = int(len(e(250, 3, 250)) > 0); r["R4_R2_5kb"] = int(len(e(5000, 3)) > 0); r["S2_same_TF"] = int(bool(set(E_[0][2].gene) & set(E_[1][2].gene))); r["R5_any_TF"] = int(bool(set(E_[0][4].gene) & set(E_[1][4].gene)))
        b_ = e(5000, 2); oth = e(5000, 4); oth = oth[oth.TF != t]; r["landing_links"] = "; ".join(sorted({f"{UG[g]}" for g in b_.gene})); gp = []
        for a, b in ((0, 1), (1, 0)): L = lands(a, b, 5000, 2); q = (i, j)[b]; gp += [(int(x), a, UG[g]) for x, g in zip(dt(L["T"].values, rs[q], re_[q]), L.gene)]
        gp.sort(); r["TSS_gap_bp"] = gp[0][0] if gp else ""; r["other_TFs"] = ",".join(sorted(set(oth.TF)))
        r["why_not_R0"] = "" if r["R0_EP"] else (f"{gp[0][2]} start is {gp[0][0]} bp outside the other region" if gp and gp[0][0] > 250 else f"both ends are promoters ({gp[0][2]})" if gp else "link of another TF only" if len(oth) else "no link lands within 5 kb"); rows.append(r)
A = pd.DataFrame(rows); A.to_csv(f"{OF}/audit.tsv", sep="\t", index=False)
with pd.ExcelWriter(f"{O}/tf_abc_hub_overlap.xlsx", engine="openpyxl", mode="a", if_sheet_exists="replace") as w: A.to_excel(w, sheet_name="se_hub_chr19_audit", index=False)
RL = [c for c in A.columns if c[:2] in ("R0", "R1", "R2", "R3", "R4", "R5", "S2")]; E1 = A.groupby("edge")[RL + ["hic_loop"]].max(); oe_ = A.groupby("edge").obs_exp.max(); E1["cls"] = EDG.cls.values[E1.index]; print("edges with rows", len(E1)); print(pd.DataFrame({"all 135": E1[RL].sum(), "on a loop (50)": E1[E1.hic_loop == 1][RL].sum()}).to_string())
print("observed / expected above 1:", int((oe_ > 1).sum()), "by class", E1.cls[oe_ > 1].value_counts().to_dict(), "loop edges among them", int(((oe_ > 1) & (E1.hic_loop == 1)).sum()))
E1["support"] = np.where(E1["R2_5kb"] == 1, "S", np.where(E1.S2_same_TF == 1, "G", "N")); print(pd.crosstab([E1.hic_loop, E1.cls], E1.support))
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70); pd.set_option("display.max_rows", 300); q = A[(A.hic_loop == 1) & (A.edge.map(E1.cls) != "EP") & ((A["R3_5kb"] == 1))].assign(now=lambda d: d.edge.map(E1.cls)).sort_values(["R2_5kb", "edge"], ascending=[False, True]); print(q[["edge", "now", "TF", "end1_label", "end2_label", "TSS_gap_bp", "landing_links", "why_not_R0", "other_TFs"]].to_string(index=False)); print(A.groupby("hic_loop").why_not_R0.apply(lambda s: s.str.replace(r"^\S+ start is \d+ bp", "start", regex=True).str.replace(r"\(.*\)", "", regex=True).value_counts()).to_string())
# one start per gene, and against the drawn gene models; genes never tested
GD = pd.read_csv(f"{OF}/genes.tsv", sep="\t"); gi_ = {g: x for x, g in enumerate(UG)}; GD["tested"] = [g in gi_ for g in GD.gene]; GD["abc_TSS"] = [int(tp[gi_[g]]) if g in gi_ else -1 for g in GD.gene]; GD["diff"] = np.where(GD.tested, GD.abc_TSS - GD.TSS, 0); print("genes in the window", len(GD), "tested", int(GD.tested.sum()), "not tested", list(GD.gene[~GD.tested])); print("start differs from the drawn model by more than 250 bp"); print(GD[GD["diff"].abs() > 250][["gene", "strand", "TSS", "abc_TSS", "diff"]].to_string(index=False)); print("several starts for one name in the ABC gene list", int(GN_[(GN_.tss > W0) & (GN_.tss < W1)].name.duplicated().sum()))
# every link of the hub regions (node level, any TF), and which are behind a supported edge
RO = []
for q in RGN.itertuples():
    l = AK[(AK.s.values < q.end) & (AK.e.values > q.start) & (AK["T"].values > W0) & (AK["T"].values <= W1)]; RO += [dict(id=q.id, TF=x.TF, gene=UG[x.gene], TSS=int(x["T"]), share=float(x.share), reads=int(x.reads)) for _, x in l.iterrows()]
RO = pd.DataFrame(RO); RO.to_csv(f"{OF}/links_all.tsv", sep="\t", index=False); print("all links of the hub regions to genes in the window: TF-region-gene", len(RO), "region-gene", len(RO.drop_duplicates(["id", "gene"])), "| drawn in the first version", 239); print("done")
