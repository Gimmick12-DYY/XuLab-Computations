# m66 (SPEC.md part a): benchmark reproducibility. Each TF unit's top-25 % cells split into two random halves (10 splits); per half, mean CP10k and log1p vs the GEM-weighted NTC reference of that half's lanes; fold change and z (m23 formula: within-GEM NTC variance) per half.
import glob, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq, scipy.sparse as sp
A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = "/work/users/d/y/dyy12/XuLab/regulatome/m23_sgrna_top25/out/matrices"; OUT = "/work/users/d/y/dyy12/XuLab/regulatome/m66_abc_diagnosis_fc50/out"; os.makedirs(OUT, exist_ok=True)
NS = 10; SEED = 20261207
gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
gs = pd.read_csv("/work/users/d/y/dyy12/XuLab/regulatome/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own].reset_index(drop=True)
CS["unit"] = [(g, gt if g in dual else ".") for g, gt in zip(CS.gene_target, CS.guide_target)]
rng = np.random.default_rng(SEED); MASK = {}
for u, d in sorted(CS.groupby("unit").groups.items()):
    ix = np.array(sorted(d)); bits = np.zeros(len(ix), np.int64)
    for s in range(NS):
        p = rng.permutation(len(ix)); a = np.zeros(len(ix), bool); a[p[:len(ix) // 2]] = True; bits |= (a.astype(np.int64) << s)
    for k, b in zip(ix, bits): MASK[(int(CS.gem.iat[k]), CS.cell_barcode.iat[k])] = (u, int(b))
Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
NM, NV, NC, NN, Det = [], [], [], [], []; ST = {}  # unit -> dict of sums
for gi, f in enumerate(fs):
    t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "total_counts", "pass_guide_filter"]).to_pandas()
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    X_ = sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G)); sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
    C_ = (sp.diags(1e4 / o.total_counts.values.astype(np.float32)) @ X_).tocsr(); L_ = C_.copy(); L_.data = np.log1p(L_.data)
    Ln = L_[ntc]; m = np.asarray(Ln.mean(0)).ravel(); m2 = np.asarray(Ln.multiply(Ln).mean(0)).ravel(); n = int(ntc.sum())
    NM.append(m); NV.append((m2 - m ** 2) * n / max(n - 1, 1)); NC.append(np.asarray(C_[ntc].mean(0)).ravel()); NN.append(n); Det.append(np.asarray((Ln > 0).sum(0)).ravel())
    rows = {}
    for r in np.flatnonzero(ok & ~ntc):
        k = MASK.get((gi, o.cell_barcode.iat[r]))
        if k is not None: rows.setdefault(k[0], []).append((r, k[1]))
    for u, rr in rows.items():
        if u not in ST: ST[u] = dict(SL=np.zeros(G), SC=np.zeros(G), N=np.zeros(len(fs)), SLA=np.zeros((NS, G)), SCA=np.zeros((NS, G)), NA=np.zeros((NS, len(fs))))
        r_ = np.array([x[0] for x in rr]); bt = np.array([x[1] for x in rr]); S = ST[u]
        S["SL"] += np.asarray(L_[r_].sum(0)).ravel(); S["SC"] += np.asarray(C_[r_].sum(0)).ravel(); S["N"][gi] += len(r_)
        for s in range(NS):
            ia = r_[((bt >> s) & 1) == 1]
            if len(ia): S["SLA"][s] += np.asarray(L_[ia].sum(0)).ravel(); S["SCA"][s] += np.asarray(C_[ia].sum(0)).ravel(); S["NA"][s, gi] += len(ia)
    print(os.path.basename(f), flush=True)
NM, NV, NC, NN = np.vstack(NM), np.vstack(NV), np.vstack(NC), np.array(NN, float); det = np.sum(Det, 0) / NN.sum(); cg = np.flatnonzero((det >= .01) & (sym != "."))
def resp(sl, sc, ng):
    n = ng.sum(); mp = sl / n; ref = (ng[:, None] * NM).sum(0) / n; var = ((ng / n ** 2 + ng ** 2 / n ** 2 / np.maximum(NN, 1))[:, None] * NV).sum(0); kc = sc / n; rc = (ng[:, None] * NC).sum(0) / n
    return ((mp - ref) / np.sqrt(var + 1e-6))[cg], np.log2((kc + .1) / (rc + .1))[cg], n
d = np.load(f"{M23}/top25_own/kd_response.npz", allow_pickle=True); assert (d["genes"].astype(str) == sym[cg].astype(str)).all(); units = d["units"].astype(str); ui = {u: i for i, u in enumerate(units)}
names, ZF, LF, ZA, LA, ZB, LB, NA_, NB_ = [], [], [], [], [], [], [], [], []
for g in sorted({k[0] for k in ST}):
    ks = sorted(k for k in ST if k[0] == g)
    for c, k in enumerate(ks):
        name = f"{g}|construct{c + 1}" if g in dual else f"{g}|all"
        if name not in ui: continue
        S = ST[k]; zf, lf, _ = resp(S["SL"], S["SC"], S["N"]); names.append(name); ZF.append(zf); LF.append(lf); za, la, zb, lb, na, nb = [], [], [], [], [], []
        for s in range(NS):
            z1, l1, n1 = resp(S["SLA"][s], S["SCA"][s], S["NA"][s]); z2, l2, n2 = resp(S["SL"] - S["SLA"][s], S["SC"] - S["SCA"][s], S["N"] - S["NA"][s]); za.append(z1); la.append(l1); zb.append(z2); lb.append(l2); na.append(n1); nb.append(n2)
        ZA.append(za); LA.append(la); ZB.append(zb); LB.append(lb); NA_.append(na); NB_.append(nb)
        print(name, "full-z max diff vs m23", float(np.nanmax(np.abs(zf - d["z"][ui[name]]))), flush=True)
f32 = lambda v: np.asarray(v, np.float32)
np.savez_compressed(f"{OUT}/halves.npz", units=np.array(names), genes=sym[cg].astype(str), z_full=f32(ZF), lfc_full=f32(LF), z_a=f32(ZA), lfc_a=f32(LA), z_b=f32(ZB), lfc_b=f32(LB), n_a=np.array(NA_), n_b=np.array(NB_)); print("done")
