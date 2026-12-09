# m67 Amendment 2: noise-only split-half reference. Per unit, two disjoint control-cell draws (half the unit's cells per lane each) vs the remaining controls of those lanes; 10 draws; units combined per TF as m57.
import glob, os, sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = f"{R}/m23_sgrna_top25/out/matrices"; O = f"{R}/m67_fc_cutoff_distribution/out"
gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own]; sel = {(int(g), b): (t, gt) for g, b, t, gt in zip(CS.gem, CS.cell_barcode, CS.gene_target, CS.guide_target)}
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
NTCX, CNT, NN, DET = [], {}, [], np.zeros(G)
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
    sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
    for r in np.flatnonzero(ok & ~ntc):
        k = sel.get((gi, o.cell_barcode.iat[r]))
        if k is None: continue
        u = (k[0], k[1] if k[0] in dual else "."); CNT.setdefault(u, np.zeros(len(fs), int))[gi] += 1
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    X_ = sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G))[ntc]; tc = o.total_counts.values[ntc].astype(np.float32)
    C_ = (sp.diags(1e4 / tc) @ X_).tocsr(); NTCX.append(C_); NN.append(C_.shape[0]); DET += np.asarray((C_ > 0).sum(0)).ravel()
    print(os.path.basename(f), C_.shape[0], flush=True); del t, o, X_
det = DET / sum(NN); cg = np.flatnonzero((det >= .01) & (sym != ".")); assert (sym[cg].astype(str) == FU["genes"].astype(str)).all()
NTCX = [m[:, cg].tocsr() for m in NTCX]; SUM = [np.asarray(m.sum(0)).ravel() for m in NTCX]
units = FU["units"].astype(str); keys = {}
for g in sorted({k[0] for k in CNT}):
    ks = sorted(k for k in CNT if k[0] == g)
    for c, k in enumerate(ks): keys[f"{g}|construct{c + 1}" if g in dual else f"{g}|all"] = k
ND = 10; OUTA = np.zeros((ND, 2, len(TFS), NGn), np.float32); rng = np.random.default_rng(20261210); short = 0
for r in range(ND):
    D = [{}, {}]
    for k, u in enumerate(units):
        ng = CNT[keys[u]]; hs = [np.zeros(len(cg)), np.zeros(len(cg))]; w = [0.0, 0.0]; rm = np.zeros(len(cg)); wr = 0.0
        for gi in np.flatnonzero(ng):
            h = max(int(ng[gi]) // 2, 1); m = min(h, (NN[gi] - 1) // 2); short += int(h - m)
            if m < 1: continue
            p = rng.permutation(NN[gi]); i1, i2 = p[:m], p[m:2 * m]; s1 = np.asarray(NTCX[gi][i1].sum(0)).ravel(); s2 = np.asarray(NTCX[gi][i2].sum(0)).ravel()
            hs[0] += s1 / m * h; hs[1] += s2 / m * h; w[0] += h; w[1] += h; rm += h * (SUM[gi] - s1 - s2) / (NN[gi] - 2 * m); wr += h
        ref = rm / wr
        t = AL.get(u.split("|")[0], u.split("|")[0])
        for q in range(2):
            a = np.full(NGn, np.nan); a[mc] = np.log2((hs[q][ci] / w[q] + .1) / (ref[ci] + .1)); D[q].setdefault(t, []).append(a)
    for q in range(2):
        M = np.nan_to_num(np.vstack([np.mean(D[q][t], 0) for t in TFS])); M[~OK] = 0; OUTA[r, q] = M
    print("draw", r, flush=True)
print("cells short:", short, flush=True)
np.savez_compressed(f"{O}/noise_halfpairs.npz", lfc=OUTA, tfs=np.asarray(TFS)); print("done", flush=True)
