# m67 Amendment 3: z (m23 formula) for the control-cell chance draws (Amendment 1 draws) and the control half pairs (Amendment 2 draws).
import glob, os, sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = f"{R}/m23_sgrna_top25/out/matrices"; O = f"{R}/m67_fc_cutoff_distribution/out"
gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own]; sel = {(int(g), b): (t, gt) for g, b, t, gt in zip(CS.gem, CS.cell_barcode, CS.gene_target, CS.guide_target)}
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
NL, CNT, NN, DET = [], {}, [], np.zeros(G)
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
    for r in np.flatnonzero(ok & ~ntc):
        k = sel.get((gi, o.cell_barcode.iat[r]))
        if k is None: continue
        u = (k[0], k[1] if k[0] in dual else "."); CNT.setdefault(u, np.zeros(len(fs), int))[gi] += 1
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    X_ = sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G))[ntc]; tc = o.total_counts.values[ntc].astype(np.float32)
    L_ = (sp.diags(1e4 / tc) @ X_).tocsr(); L_.data = np.log1p(L_.data); NL.append(L_); NN.append(L_.shape[0]); DET += np.asarray((L_ > 0).sum(0)).ravel()
    print(os.path.basename(f), L_.shape[0], flush=True); del t, o, X_
det = DET / sum(NN); cg = np.flatnonzero((det >= .01) & (sym != ".")); assert (sym[cg].astype(str) == FU["genes"].astype(str)).all()
NL = [m[:, cg].tocsr() for m in NL]; SUM = [np.asarray(m.sum(0)).ravel() for m in NL]
NV = []
for m, n in zip(NL, NN):
    mu = SUM[len(NV)] / n; m2 = np.asarray(m.multiply(m).sum(0)).ravel() / n; NV.append((m2 - mu ** 2) * n / max(n - 1, 1))
units = FU["units"].astype(str); keys = {}
for g in sorted({k[0] for k in CNT}):
    ks = sorted(k for k in CNT if k[0] == g)
    for c, k in enumerate(ks): keys[f"{g}|construct{c + 1}" if g in dual else f"{g}|all"] = k
def tfmat(D):
    M = np.nan_to_num(np.vstack([np.mean(D[t], 0) for t in TFS])); M[~OK] = 0; return M
def put(D, u, v):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); a[mc] = v[ci]; D.setdefault(t, []).append(a)
ND = 10
# part 1: same draws as m67_noise.py (seed 20261209)
ZF = np.zeros((ND, len(TFS), NGn), np.float32); rng = np.random.default_rng(20261209)
for r in range(ND):
    D = {}
    for k, u in enumerate(units):
        ng = CNT[keys[u]]; n = ng.sum(); sm = np.zeros(len(cg)); ref = np.zeros(len(cg)); var = np.zeros(len(cg))
        for gi in np.flatnonzero(ng):
            m = min(int(ng[gi]), NN[gi] - 1); idx = rng.choice(NN[gi], size=m, replace=False); ds = np.asarray(NL[gi][idx].sum(0)).ravel()
            sm += ds * (ng[gi] / m); ref += ng[gi] * (SUM[gi] - ds) / (NN[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (NN[gi] - m)) * NV[gi]
        put(D, u, (sm / n - ref / n) / np.sqrt(var + 1e-6))
    ZF[r] = tfmat(D); print("full draw", r, flush=True)
# part 2: same half pairs as m67_repro_stream.py (seed 20261210)
ZH = np.zeros((ND, 2, len(TFS), NGn), np.float32); rng = np.random.default_rng(20261210)
for r in range(ND):
    D = [{}, {}]
    for k, u in enumerate(units):
        ng = CNT[keys[u]]; hs = [np.zeros(len(cg)), np.zeros(len(cg))]; H = 0.0; ref = np.zeros(len(cg)); hv = []
        for gi in np.flatnonzero(ng):
            h = max(int(ng[gi]) // 2, 1); m = min(h, (NN[gi] - 1) // 2)
            if m < 1: continue
            p = rng.permutation(NN[gi]); i1, i2 = p[:m], p[m:2 * m]; s1 = np.asarray(NL[gi][i1].sum(0)).ravel(); s2 = np.asarray(NL[gi][i2].sum(0)).ravel()
            hs[0] += s1 / m * h; hs[1] += s2 / m * h; H += h; ref += h * (SUM[gi] - s1 - s2) / (NN[gi] - 2 * m); hv.append((h, NN[gi] - 2 * m, gi))
        var = sum((h / H ** 2 + h ** 2 / H ** 2 / nr) * NV[gi] for h, nr, gi in hv)
        for q in range(2): put(D[q], u, (hs[q] / H - ref / H) / np.sqrt(var + 1e-6))
    for q in range(2): ZH[r, q] = tfmat(D[q])
    print("half draw", r, flush=True)
np.savez_compressed(f"{O}/noise_z.npz", z_full=ZF, z_halves=ZH, tfs=np.asarray(TFS)); print("done", flush=True)
