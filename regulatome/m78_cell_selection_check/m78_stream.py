# m78 (SPEC.md): z, control-draw z and split-half TF x TF correlation for each cell selection. Reading and z as m75_response.py / m67_z_stream.py.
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
rng = np.random.default_rng(20261215)
Ma = np.zeros((nf, ng_)); Va = np.zeros((nf, ng_)); SU = np.zeros((nf, ng_)); Na = np.zeros(nf, int); det = np.zeros(ng_); CP = np.zeros((nf, ng_)); Mh = np.zeros((2, NS, nf, ng_), np.float32); Vh = np.zeros((2, NS, nf, ng_), np.float32); Nh = np.zeros((2, nf)); blocks, obs, NL = [], [], []
def mv(s1, s2, n): m = s1 / n; return m, np.maximum(s2 / n - m ** 2, 0) * n / max(n - 1, 1)
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    L = sp.diags(1e4 / o.total_counts.values.astype(np.float32)) @ sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G)); L = L.tocsr()[:, cand]; C10 = L.copy(); L.data = np.log1p(L.data)
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting"); keep = ok & ~(o.gene_target.values == "Non-Targeting")
    T = L[ntc].tocsr(); n = T.shape[0]; T2 = T.multiply(T).tocsr(); s1 = np.asarray(T.sum(0)).ravel().astype(float); s2 = np.asarray(T2.sum(0)).ravel().astype(float); Ma[gi], Va[gi] = mv(s1, s2, n); SU[gi] = s1; Na[gi] = n; det += np.asarray((T > 0).sum(0)).ravel(); CP[gi] = np.asarray(C10[ntc].mean(0)).ravel(); NL.append(T)
    I = np.zeros((NS, n), np.float32); h = n // 2
    for k in range(NS): I[k, rng.permutation(n)[:h]] = 1
    a1 = (T.T @ I.T).T.astype(float); a2 = (T2.T @ I.T).T.astype(float); Nh[0, gi], Nh[1, gi] = h, n - h; Mh[0, :, gi], Vh[0, :, gi] = mv(a1, a2, h); Mh[1, :, gi], Vh[1, :, gi] = mv(s1 - a1, s2 - a2, n - h)
    blocks.append(L[keep]); obs.append(o.loc[keep, ["cell_barcode"]].assign(gem=gi)); del L, C10, T2
L = sp.vstack(blocks).tocsr(); C = pd.concat(obs, ignore_index=True); assert (S.cell_barcode.values == C.cell_barcode.values).all() and (S.gem.values == C.gem.values).all(); gem = S.gem.values; det = det / Na.sum(); last = {}
for k in range(ng_):
    if det[k] >= .01: last[csym[k]] = k
col = np.array([last.get(g, -1) for g in UG]); assert (col >= 0).all(); print("cells", L.shape, "NTC", Na.sum(), flush=True)
def z_(ix, M, V, N):
    mp = np.asarray(L[ix].mean(0)).ravel(); ng = np.bincount(gem[ix], minlength=nf).astype(float); u = np.flatnonzero(ng); w = ng[u]; n = w.sum(); ref = (w[:, None] * M[u]).sum(0) / n; var = ((w / n ** 2 + w ** 2 / n ** 2 / np.maximum(N[u], 1))[:, None] * V[u]).sum(0); return ((mp - ref) / np.sqrt(var + 1e-6))[col]
# selections
gt = S.gene_target.values.astype(str); gp = S.guide_target.values.astype(str); pct = S.groupby("gem").sg_umi.rank(pct=True).values; t25 = S.top25_own.values.astype(bool); SEL = {"top25": t25, "top50": np.zeros(len(S), bool), "all": np.ones(len(S), bool)}; RD = [np.zeros(len(S), bool) for _ in range(ND)]
for g in tars:
    ix = np.flatnonzero(gt == g); n5 = int(round(.5 * len(ix))); n2 = int(t25[ix].sum()); SEL["top50"][ix[np.lexsort((rng.random(len(ix)), -pct[ix], ~t25[ix]))][:n5]] = True
    for r in RD: r[rng.choice(ix, n2, replace=False)] = True
for d in range(ND): SEL[f"rand25_{d}"] = RD[d]
def units(m):
    U = {}
    for g in tars:
        ix = np.flatnonzero((gt == g) & m); parts = [ix[gp[ix] == p] for p in sorted(set(gp[gt == g]))] if g in dual else [ix]
        for c, q in enumerate(parts):
            if len(q) >= MINC: U[(g, c)] = q
    return U
U = {s: units(m) for s, m in SEL.items()}; own = np.zeros((79, len(UG)), bool)
for i, t in enumerate(P79): own[i] = np.isin(UG, [g for g in tars if AL.get(g, g) == t] + [t])
def tfmat(D):
    M = np.full((79, len(UG)), np.nan)
    for i, t in enumerate(P79):  # mean over the units of a target, then over targets (HP1)
        v = [np.mean([D[k] for k in D if k[0] == g], 0) for g in sorted({k[0] for k in D if AL.get(k[0], k[0]) == t})]
        if v: M[i] = np.mean(v, 0)
    M[own] = np.nan; return M
OUT = {}; inf = []
for s, us in U.items():
    OUT[f"z|{s}"] = tfmat({k: z_(ix, Ma, Va, Na) for k, ix in us.items()}).astype(np.float32)
    for (g, c), ix in us.items():
        fold = np.nan
        if g in ow: w = np.bincount(gem[ix], minlength=nf).astype(float); fold = float(np.expm1(L[ix][:, ow[g]].toarray()).mean() / max((w * CP[:, ow[g]]).sum() / w.sum(), 1e-9))
        inf.append(dict(selection=s, TF=AL.get(g, g), target=g, unit=c, cells=len(ix), own_gene_fold=fold))
    print(s, "units", len(us), "TFs", int(np.isfinite(OUT[f'z|{s}']).any(1).sum()), flush=True)
tix = [P79.index(t) for t in F["tfs"].astype(str)]; d = np.abs(OUT["z|top25"][tix] - F["Z"])[F["OK"]]; print("top 25 % vs z_top25, max difference", np.nanmax(d), "undefined", int(np.isnan(d).sum())); assert np.nanmax(d) < .01 and not np.isnan(d).any()
# chance: control cells with the unit's lane composition
for s in ("top25", "top50", "all"):
    Zc = np.zeros((ND, 79, len(UG)), np.float32)
    for r in range(ND):
        D = {}
        for k, ix in U[s].items():
            ng = np.bincount(gem[ix], minlength=nf); n = ng.sum(); sm = np.zeros(ng_); ref = np.zeros(ng_); var = np.zeros(ng_)
            for gi in np.flatnonzero(ng): m = min(int(ng[gi]), Na[gi] - 1); ds = np.asarray(NL[gi][rng.choice(Na[gi], m, replace=False)].sum(0)).ravel(); sm += ds * (ng[gi] / m); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m)) * Va[gi]
            D[k] = ((sm - ref) / n / np.sqrt(var + 1e-6))[col]
        Zc[r] = tfmat(D)
    OUT[f"chance|{s}"] = Zc; print("chance", s, flush=True)
# split halves
free = ~own.any(0); print("genes for split halves", int(free.sum())); n25 = {k: len(ix) for k, ix in U["top25"].items()}
def half_corr(get, s):
    D = [{}, {}]
    for k, ix in get.items():
        p = rng.permutation(ix); h = len(p) // 2
        for q, part in enumerate((p[:h], p[h:])): D[q][k] = z_(part, Mh[q, s], Vh[q, s], Nh[q])
    M = [tfmat(x)[:, free] for x in D]; r = np.full((79, 79), np.nan); ok = np.flatnonzero(np.isfinite(M[0]).all(1) & np.isfinite(M[1]).all(1)); N = []
    for m in M: v = rankdata(m[ok], axis=1); v -= v.mean(1, keepdims=True); N.append(v / np.sqrt((v ** 2).sum(1, keepdims=True)))
    r[np.ix_(ok, ok)] = N[0] @ N[1].T; return r
thin = lambda us: {k: rng.permutation(us[k])[:n25[k]] for k in us if k in n25}
for s in ("top25", "top50", "all"):
    OUT[f"half_full|{s}"] = np.mean([half_corr(U[s], q) for q in range(NS)], 0); print("halves", s, flush=True)
    OUT[f"half_equal|{s}"] = np.mean([half_corr(thin(U[s]), q) for q in range(NS)], 0); print("halves, equal cells", s, flush=True)
OUT["half_full|rand25"] = OUT["half_equal|rand25"] = np.mean([half_corr(U[f"rand25_{q // 2}"], q) for q in range(NS)], 0)
np.savez_compressed(f"{O_}/selections.npz", tfs=np.array(P79), genes=UG, free=free, **OUT); pd.DataFrame(inf).to_csv(f"{O_}/units.tsv", sep="\t", index=False); print("done")
