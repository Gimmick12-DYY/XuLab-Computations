# m84 (SPEC.md, "Single knockdowns"), step 1, snapatac2 env: fold change and z of every tested gene for single perturbations, all cells of the target pooled, and 10 draws of control cells with the same cell numbers and lanes.
import os, numpy as np
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("Z0, F0, C0 = both_(")]; exec(s)
O = f"{R}/m84_redo/out/fold_change_distribution"; M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); ug = np.array(UG).astype(str); assert (ug == M8["genes"].astype(str)).all(); OKG = M8["OK"].any(0)
OURS = ["E4F1", "NRF1", "NME2", "CTCF", "MAZ", "EZH2", "RBBP4", "ZNF768"]; SET = {t: (L[np.flatnonzero(gt == t)], gem[gt == t]) for t in OURS}; X, Y = {}, {}
for gi, f in enumerate(fs):  # other targets of the screen that are on disk: the cohesin genes of m26
    q = f"{A}/cohesin_cells/{os.path.basename(f)}"
    if not os.path.exists(q): continue
    t = pq.read_table(q, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "total_counts", "pass_guide_filter"]).to_pandas()
    if not len(o): continue
    a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
    C_ = (sp.diags(1e4 / o.total_counts.values.astype(np.float32)) @ sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G))).tocsr()[:, cand]; C_.data = np.log1p(C_.data); ok = (o.pass_guide_filter.values == 1) & np.isfinite(sgu.reindex(o.cell_barcode.values).values)
    for g in set(o.gene_target.values[ok]): k = np.flatnonzero(ok & (o.gene_target.values == g)); X.setdefault(g, []).append(C_[k]); Y.setdefault(g, []).append(np.full(len(k), gi))
for g in X:
    if g not in SET: SET[g] = (sp.vstack(X[g]).tocsr(), np.concatenate(Y[g]))
def stat(Q, gm):
    ng = np.bincount(gm, minlength=nf).astype(float); u = np.flatnonzero(ng); w = ng[u]; n = w.sum(); ref = (w[:, None] * Ma[u]).sum(0) / n; var = ((w / n ** 2 + w ** 2 / n ** 2 / np.maximum(Na[u], 1))[:, None] * Va[u]).sum(0); E = Q.copy(); E.data = np.expm1(E.data)
    return (np.asarray(Q.mean(0)).ravel() - ref) / np.sqrt(var + 1e-6), np.asarray(E.mean(0)).ravel(), (w[:, None] * CP[u]).sum(0) / n
Q8 = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); FN, CN = Q8["lfc"].copy(), Q8["control"].copy(); tfc = np.array([AL.get(x, x) for x in gt])  # fold changes of the TFs with several guide pairs, cells pooled as in the corrected z
for t in M8["pooled_tfs"].astype(str): i = list(M8["tfs"].astype(str)).index(t); z, a, b = stat(L[np.flatnonzero(tfc == t)], gem[tfc == t]); ok = M8["OK"][i]; print(t, "max z difference to the corrected matrix", np.abs(z[col] - M8["Z"][i])[ok].max(), "r of fold change, averaged and pooled", np.corrcoef(FN[i, ok], lfc(a, b)[col][ok])[0, 1]); FN[i, ok] = lfc(a, b)[col][ok]; CN[i, ok] = b[col][ok]
np.savez_compressed(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", tfs=M8["tfs"], lfc=FN, control=CN)
rng = np.random.default_rng(20261220); OUT = {}
for t, (Q, gm) in SET.items():
    z, a, b = stat(Q, gm); ng = np.bincount(gm, minlength=nf); n = ng.sum(); FD, ZD = [], []; k = np.flatnonzero(csym == t); own_ = (float(a[k[0]]), float(b[k[0]])) if len(k) else (np.nan, np.nan)
    for _ in range(10):
        sm, ref, var, sc, rc = [np.zeros(ng_) for _ in range(5)]
        for gi in np.flatnonzero(ng): m = min(int(ng[gi]), Na[gi] - 1); x = NL[gi][rng.choice(Na[gi], m, replace=False)]; ds = np.asarray(x.sum(0)).ravel(); e = x.copy(); e.data = np.expm1(e.data); dc = np.asarray(e.sum(0)).ravel(); sm += ds * (ng[gi] / m); ref += ng[gi] * (SU[gi] - ds) / (Na[gi] - m); var += (ng[gi] / n ** 2 + ng[gi] ** 2 / n ** 2 / (Na[gi] - m)) * Va[gi]; sc += dc * (ng[gi] / m); rc += ng[gi] * (CP[gi] * Na[gi] - dc) / (Na[gi] - m)
        ZD.append(((sm - ref) / n / np.sqrt(var + 1e-6))[col]); FD.append(lfc(sc / n, rc / n)[col])
    OUT.update({f"{t}|lfc": lfc(a, b)[col].astype(np.float32), f"{t}|z": z[col].astype(np.float32), f"{t}|control": b[col].astype(np.float32), f"{t}|draw_lfc": np.array(FD, np.float32), f"{t}|draw_z": np.array(ZD, np.float32), f"{t}|info": np.array([n, (ng > 0).sum(), *own_])}); print(t, int(n), "own gene", own_, flush=True)
[print("check", t, "max z difference to the corrected matrix", np.abs(OUT[f"{t}|z"] - M8["Z"][i])[M8["OK"][i]].max()) for t in OURS for i in [list(M8["tfs"].astype(str)).index(t)]]; np.savez_compressed(f"{O}/single_knockdowns.npz", genes=ug, ok=OKG, ours=np.array(OURS), all=np.array(list(SET)), **OUT); print("done")
