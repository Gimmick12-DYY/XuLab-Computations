# m78 amendment 1 (SPEC.md): the same with control cells matched by sgRNA UMI or total UMI. Reading and z as m75_response.py / m67_z_stream.py.
import glob
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp
from scipy.stats import rankdata
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; A = f"{X}/data/x_atlas_orion"; O_ = f"{R}/m78_cell_selection_check/out"; MX = f"{R}/m23_sgrna_top25/out/matrices"; NS, ND, MINC = 20, 10, 25
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); UG = F["genes"].astype(str); P79 = [l.strip() for l in open(f"{R}/m1_binding/v2/tfs.txt") if l.strip()]
AL = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
S = pd.read_csv(f"{MX}/cell_selection.tsv.gz", sep="\t"); tars = sorted(set(S.gene_target)); print("targets", len(tars))
gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
cand = np.flatnonzero(np.isin(sym.astype(str), np.r_[UG, tars])); ng_ = len(cand); csym = sym[cand].astype(str); ow = {g: np.flatnonzero(csym == g) for g in tars}; ow = {g: v[0] for g, v in ow.items() if len(v)}; owc = np.array(sorted(ow.values()))
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet")); nf = len(fs)
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
rng = np.random.default_rng(20261216); NST, MINS = 20, 20
det = np.zeros(ng_); blocks, obs, NL, NO = [], [], [], []
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "total_counts", "pass_guide_filter"]).to_pandas()
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    L = (sp.diags(1e4 / o.total_counts.values.astype(np.float32)) @ sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G))).tocsr()[:, cand]; L.data = np.log1p(L.data)
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting"); keep = ok & ~(o.gene_target.values == "Non-Targeting"); I = pd.DataFrame(dict(cell_barcode=o.cell_barcode.values, gem=gi, sg=sg, total=o.total_counts.values.astype(float), genes=np.diff(ptr)))
    NL.append(L[ntc]); NO.append(I[ntc]); det += np.asarray((L[ntc] > 0).sum(0)).ravel(); blocks.append(L[keep]); obs.append(I[keep]); del L
N_ = sp.vstack(NL).tocsr(); NC = pd.concat(NO, ignore_index=True); L = sp.vstack(blocks).tocsr(); C = pd.concat(obs, ignore_index=True); del NL, blocks; assert (S.cell_barcode.values == C.cell_barcode.values).all() and (S.gem.values == C.gem.values).all(); N2 = N_.multiply(N_).tocsr(); CPN = N_.copy(); CPN.data = np.expm1(CPN.data); det = det / len(NC); last = {}
for k in range(ng_):
    if det[k] >= .01: last[csym[k]] = k
col = np.array([last.get(g, -1) for g in UG]); assert (col >= 0).all(); print("cells", L.shape, "controls", N_.shape, flush=True)
def strata(v):  # lane x 20 strata of v, from the controls; small strata go to the nearest one with >= 20 controls
    gn, gc = np.zeros(len(NC), int), np.zeros(len(C), int)
    for g in range(nf):
        i, k = np.flatnonzero(NC.gem.values == g), np.flatnonzero(C.gem.values == g); s = np.sort(NC[v].values[i]); K = int(np.clip(len(s) // 25, 1, NST)); p = lambda x: np.minimum(np.searchsorted(s, x, "left"), np.searchsorted(s, s[-1], "left")) * K // len(s); a, b = p(NC[v].values[i]), p(C[v].values[k]); n = np.bincount(a, minlength=NST); good = np.flatnonzero(n >= min(MINS, n.max())); mp = good[np.abs(np.arange(NST)[:, None] - good[None]).argmin(1)]; gn[i] = g * NST + mp[a]; gc[k] = g * NST + mp[b]
    return gn, gc, nf * NST
npct = NC.groupby("gem").sg.rank(pct=True).values; hiN = npct > .75
CTL = {"lane": (NC.gem.values.copy(), C.gem.values, nf), "cut": (np.where(hiN, NC.gem.values, -1), C.gem.values, nf), "guide": strata("sg"), "total": strata("total")}
def moments(gn, ng):  # mean, variance, number per control group
    m = np.flatnonzero(gn >= 0); W = sp.csr_matrix((np.ones(len(m)), (gn[m], m)), shape=(ng, len(NC))); n = np.bincount(gn[m], minlength=ng).astype(float); a = (W @ N_).toarray(); b = (W @ N2).toarray(); d = np.maximum(n, 1)[:, None]; mu = a / d; return mu, np.maximum(b / d - mu ** 2, 0) * d / np.maximum(d - 1, 1), n, a
def z_(ix, gc, M, V, N):
    mp = np.asarray(L[ix].mean(0)).ravel(); w = np.bincount(gc[ix], minlength=len(N)).astype(float); u = np.flatnonzero(w); assert (N[u] >= 2).all(); w = w[u]; n = w.sum(); ref = (w[:, None] * M[u]).sum(0) / n; var = ((w / n ** 2 + w ** 2 / n ** 2 / N[u])[:, None] * V[u]).sum(0); return ((mp - ref) / np.sqrt(var + 1e-6))[col]
gt = S.gene_target.values.astype(str); gp = S.guide_target.values.astype(str); t25 = S.top25_own.values.astype(bool); ALL = np.ones(len(S), bool)
def units(m):
    U = {}
    for g in tars:
        ix = np.flatnonzero((gt == g) & m); parts = [ix[gp[ix] == p] for p in sorted(set(gp[gt == g]))] if g in dual else [ix]
        for c, q in enumerate(parts):
            if len(q) >= MINC: U[(g, c)] = q
    return U
U = {"top25": units(t25), "all": units(ALL)}; own = np.zeros((79, len(UG)), bool)
for i, t in enumerate(P79): own[i] = np.isin(UG, [g for g in tars if AL.get(g, g) == t] + [t])
def tfmat(D):
    M = np.full((79, len(UG)), np.nan)
    for i, t in enumerate(P79):  # mean over the units of a target, then over targets (HP1)
        v = [np.mean([D[k] for k in D if k[0] == g], 0) for g in sorted({k[0] for k in D if AL.get(k[0], k[0]) == t})]
        if v: M[i] = np.mean(v, 0)
    M[own] = np.nan; return M
OUT = {}; inf = []; VAR = [("top25", "lane"), ("top25", "cut"), ("top25", "guide"), ("top25", "total"), ("all", "lane"), ("all", "guide"), ("all", "total")]; free = ~own.any(0); n25 = {k: len(ix) for k, ix in U["top25"].items()}; print("genes for split halves", int(free.sum()))
def corr(D):
    M = [tfmat(x)[:, free] for x in D]; r = np.full((79, 79), np.nan); ok = np.flatnonzero(np.isfinite(M[0]).all(1) & np.isfinite(M[1]).all(1)); N = []
    for m in M: v = rankdata(m[ok], axis=1); v -= v.mean(1, keepdims=True); N.append(v / np.sqrt((v ** 2).sum(1, keepdims=True)))
    r[np.ix_(ok, ok)] = N[0] @ N[1].T; return r
for ct in ("lane", "cut", "guide", "total"):
    gn, gc, ng = CTL[ct]; M, V, N, SU = moments(gn, ng); sels = [s for s, c in VAR if c == ct]; CPM_ = (sp.csr_matrix((np.ones((gn >= 0).sum()), (gn[gn >= 0], np.flatnonzero(gn >= 0))), shape=(ng, len(NC))) @ CPN[:, owc]).toarray() / np.maximum(N, 1)[:, None]; oj = {c: k for k, c in enumerate(owc)}; members = [np.flatnonzero(gn == g) for g in range(ng)]
    for s in sels:
        nm = f"{s}_{ct}"; OUT[f"z|{nm}"] = tfmat({k: z_(ix, gc, M, V, N) for k, ix in U[s].items()}).astype(np.float32)
        for (g, c), ix in U[s].items():
            fold = np.nan
            if g in ow: w = np.bincount(gc[ix], minlength=ng).astype(float); fold = float(np.expm1(L[ix][:, ow[g]].toarray()).mean() / max((w * CPM_[:, oj[ow[g]]]).sum() / w.sum(), 1e-9))
            inf.append(dict(selection=nm, TF=AL.get(g, g), target=g, unit=c, cells=len(ix), own_gene_fold=fold))
        Zc = np.zeros((ND, 79, len(UG)), np.float32)
        for r in range(ND):
            D = {}
            for k, ix in U[s].items():
                w = np.bincount(gc[ix], minlength=ng); n = w.sum(); sm, ref, var = np.zeros(ng_), np.zeros(ng_), np.zeros(ng_)
                for q in np.flatnonzero(w): m = min(int(w[q]), int(N[q]) - 2); ds = np.asarray(N_[rng.choice(members[q], m, replace=False)].sum(0)).ravel(); sm += ds * (w[q] / m); ref += w[q] * (SU[q] - ds) / (N[q] - m); var += (w[q] / n ** 2 + w[q] ** 2 / n ** 2 / (N[q] - m)) * V[q]
                D[k] = ((sm - ref) / n / np.sqrt(var + 1e-6))[col]
            Zc[r] = tfmat(D)
        OUT[f"chance|{nm}"] = Zc; print("z and chance", nm, flush=True)
    H = {(s, m): [] for s in sels for m in ("full", "equal")}
    for q in range(NS):
        hf = np.full(len(NC), -1); hb = np.full(len(NC), -1)
        for mb in members:
            p = rng.permutation(mb); h = len(p) // 2; hf[p[:h]] = gn[p[:h]]; hb[p[h:]] = gn[p[h:]]
        MO = [moments(hf, ng)[:3], moments(hb, ng)[:3]]
        for s in sels:
            for m in ("full", "equal"):
                D = [{}, {}]
                for k, ix in U[s].items():
                    if m == "equal" and k not in n25: continue
                    p = rng.permutation(ix); p = p[:n25[k]] if m == "equal" else p; h = len(p) // 2
                    for e, part in enumerate((p[:h], p[h:])): D[e][k] = z_(part, gc, *MO[e])
                H[s, m].append(corr(D))
    for (s, m), v in H.items(): OUT[f"half_{m}|{s}_{ct}"] = np.mean(v, 0)
    print("halves", ct, flush=True)
tix = [P79.index(t) for t in F["tfs"].astype(str)]; d = np.abs(OUT["z|top25_lane"][tix] - F["Z"])[F["OK"]]; print("top 25 % vs z_top25, max difference", np.nanmax(d)); assert np.nanmax(d) < .01
# what differs between high-sgRNA and other cells
rows = []
for nm, D, hi in (("controls, top 25 % by sgRNA vs rest", NC, hiN), ("knockdown cells, selected vs rest", C, t25)):
    for v in ("sg", "total", "genes"): x = D.assign(h=hi).groupby(["gem", "h"])[v].median().unstack(); rows.append(dict(cells=nm, measure={"sg": "sgRNA UMI", "total": "total UMI", "genes": "genes detected"}[v], high=D[v][hi].median(), rest=D[v][~hi].median(), median_ratio_within_lane=(x[True] / x[False]).median(), lanes_high_larger=int((x[True] > x[False]).sum()), lanes=len(x), spearman_with_sgRNA=float(pd.DataFrame(dict(a=D.groupby("gem")[v].rank(pct=True), b=D.groupby("gem").sg.rank(pct=True))).corr().iloc[0, 1])))
DS = pd.DataFrame(rows); a = moments(np.where(hiN, NC.gem.values, -1), nf); b = moments(np.where(~hiN, NC.gem.values, -1), nf); w = a[2] / a[2].sum(); df = ((a[0] - b[0]) * w[:, None]).sum(0); se = np.sqrt(((a[1] / np.maximum(a[2], 1)[:, None] + b[1] / np.maximum(b[2], 1)[:, None]) * w[:, None] ** 2).sum(0) + 1e-12); zz = (df / se)[col]; df = df[col]; mz = np.nanmean(OUT["z|top25_lane"], 0); ma = np.nanmean(OUT["z|all_lane"], 0); g = np.isfinite(mz) & np.isfinite(zz)
TG = pd.DataFrame(dict(gene=UG, log_difference=df, z_high_vs_rest=zz, mean_z_top25=mz, mean_z_all_cells=ma)).sort_values("z_high_vs_rest"); per = np.array([np.corrcoef(rankdata(zz[k]), rankdata(v[k]))[0, 1] for v in OUT["z|top25_lane"][tix] for k in [np.isfinite(v)]]); print(DS.round(3).to_string(index=False)); print("genes |z| >= 3, high vs rest controls:", int((np.abs(zz) >= 3).sum()), "up", int((zz >= 3).sum())); print("Spearman of control difference with mean top-25 % z:", np.corrcoef(rankdata(zz[g]), rankdata(mz[g]))[0, 1], "; with mean all-cell z:", np.corrcoef(rankdata(zz[g]), rankdata(ma[g]))[0, 1], "; with each TF's top-25 % z, median", np.median(per), "range", per.min(), per.max()); print("higher in high-sgRNA controls\n", TG.tail(20)[::-1].round(3).to_string(index=False)); print("lower\n", TG.head(20).round(3).to_string(index=False)); DS.to_csv(f"{O_}/controls_description.tsv", sep="\t", index=False); TG.to_csv(f"{O_}/controls_gene_difference.tsv", sep="\t", index=False)
np.savez_compressed(f"{O_}/selections_controls.npz", tfs=np.array(P79), genes=UG, free=free, **OUT); pd.DataFrame(inf).to_csv(f"{O_}/units_controls.tsv", sep="\t", index=False); print("done")
