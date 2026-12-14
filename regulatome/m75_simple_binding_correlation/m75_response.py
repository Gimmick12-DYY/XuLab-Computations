# m75 (SPEC.md) noise ceiling, response: 20 random splits of top-25 % cells and NTC cells; z per half by the m23 recipe.
import glob, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp
X = "/work/users/d/y/dyy12/XuLab"; R = f"{X}/regulatome"; A = f"{X}/data/x_atlas_orion"; O_ = f"{R}/m75_simple_binding_correlation/out"; MX = f"{R}/m23_sgrna_top25/out/matrices"; NS = 20
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); UG = F["genes"].astype(str); Zref = F["Z"]; OK = F["OK"]
gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
cand = np.flatnonzero(np.isin(sym.astype(str), UG)); ng_ = len(cand)
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet")); nf = len(fs)
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
rng = np.random.default_rng(20261214)
Ma = np.zeros((nf, ng_)); Va = np.zeros((nf, ng_)); Na = np.zeros(nf); det = np.zeros(ng_); Mh = np.zeros((2, NS, nf, ng_), np.float32); Vh = np.zeros((2, NS, nf, ng_), np.float32); Nh = np.zeros((2, nf)); blocks, obs = [], []
def mv(s1, s2, n): m = s1 / n; return m, np.maximum(s2 / n - m ** 2, 0) * n / max(n - 1, 1)
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    L = sp.diags(1e4 / o.total_counts.values.astype(np.float32)) @ sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G)); L = L.tocsr()[:, cand]; L.data = np.log1p(L.data)
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting"); keep = ok & ~(o.gene_target.values == "Non-Targeting")
    T = L[ntc].tocsr(); n = T.shape[0]; T2 = T.multiply(T).tocsr(); s1 = np.asarray(T.sum(0)).ravel().astype(float); s2 = np.asarray(T2.sum(0)).ravel().astype(float); Ma[gi], Va[gi] = mv(s1, s2, n); Na[gi] = n; det += np.asarray((T > 0).sum(0)).ravel()
    I = np.zeros((NS, n), np.float32); h = n // 2
    for k in range(NS): I[k, rng.permutation(n)[:h]] = 1
    a1 = (T.T @ I.T).T.astype(float); a2 = (T2.T @ I.T).T.astype(float); Nh[0, gi], Nh[1, gi] = h, n - h
    Mh[0, :, gi], Vh[0, :, gi] = mv(a1, a2, h); Mh[1, :, gi], Vh[1, :, gi] = mv(s1 - a1, s2 - a2, n - h)
    blocks.append(L[keep]); obs.append(o.loc[keep, ["cell_barcode", "gene_target", "guide_target"]].assign(gem=gi))
L = sp.vstack(blocks).tocsr(); C = pd.concat(obs, ignore_index=True); S = pd.read_csv(f"{MX}/cell_selection.tsv.gz", sep="\t"); assert (S.cell_barcode.values == C.cell_barcode.values).all() and (S.gem.values == C.gem.values).all()
gem = C.gem.values; det = det / Na.sum(); last = {}
for k, c in enumerate(cand):
    if det[k] >= .01: last[str(sym[c])] = k  # last occurrence of a duplicated symbol, as m23_eval
col = np.array([last.get(g, -1) for g in UG]); print("genes without column", int((col < 0).sum()), "NTC", int(Na.sum()), "targeted", len(C), flush=True)
def z_(ix, M, V, N):
    mp = np.asarray(L[ix].mean(0)).ravel(); ng = np.bincount(gem[ix], minlength=nf).astype(float); u = np.flatnonzero(ng); w = ng[u]; n = w.sum(); ref = (w[:, None] * M[u]).sum(0) / n; var = ((w / n ** 2 + w ** 2 / n ** 2 / np.maximum(N[u], 1))[:, None] * V[u]).sum(0); return ((mp - ref) / np.sqrt(var + 1e-6))[col]
Q = pd.read_csv(f"{MX}/top25_own/guide_qc.tsv", sep="\t"); Q = Q[(Q.kept == 1) & Q.kind.isin(["all", "construct"])]; ALIAS = {"ZUP1": "ZUFSP"}
units = {t: [] for t in TFS}; gt = S.gene_target.values.astype(str); gp = S.guide_target.values.astype(str); top = S.top25_own.values.astype(bool)
for r in Q.itertuples():
    t = ALIAS.get(r.tf, r.tf)
    if t not in units: continue
    ix = np.flatnonzero(top & (gt == r.tf) & ((gp == str(r.guide_pair)) if r.kind == "construct" else True)); assert len(ix) == r.n_used, (r.unit, len(ix), r.n_used); units[t].append(ix)
chk = []; H = np.full((2, NS, len(TFS), len(UG)), np.nan, np.float32)
for i, t in enumerate(TFS):
    assert units[t], t
    z = np.mean([z_(ix, Ma, Va, Na) for ix in units[t]], 0); k = OK[i]; chk.append((t, sum(map(len, units[t])), np.corrcoef(z[k], Zref[i, k])[0, 1], np.abs(z[k] - Zref[i, k]).max()))
    for s in range(NS):
        P = [rng.permutation(ix) for ix in units[t]]
        for h in (0, 1): H[h, s, i] = np.mean([z_(p[:len(p) // 2] if h == 0 else p[len(p) // 2:], Mh[h, s], Vh[h, s], Nh[h]) for p in P], 0)
K = pd.DataFrame(chk, columns=["TF", "cells", "r_with_z_top25", "max_abs_diff"]); print(K.r_with_z_top25.min(), K.max_abs_diff.max(), flush=True); K.to_csv(f"{O_}/response_check.tsv", sep="\t", index=False); assert K.r_with_z_top25.min() > .999
np.savez_compressed(f"{O_}/response_halves.npz", H=H, tfs=TFS, genes=UG, cells=K.cells.values); print("done")
