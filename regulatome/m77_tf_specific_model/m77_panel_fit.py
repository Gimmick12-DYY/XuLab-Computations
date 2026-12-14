# m77 amendment 1 (SPEC.md): one task = (rung, label) or (k, draw) of the gain curve. All pairs; m64 LightGBM settings, folds and seed (as m76_fit.py).
import sys, os, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from m77_stats import specific
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m77_tf_specific_model/out"; M64 = f"{R}/m64_stage2_ml"
assert hashlib.sha256(open(f"{M64}/tf_folds.tsv", "rb").read()).hexdigest() == open(f"{M64}/tf_folds.tsv.sha256").read().split()[0]
RUNGS = ["S1", "C1", "C2", "S2", "S2A", "S3"]; LABS = ["z2", "reg", "dir", "spec"]; TASKS = [(r, l) for l in LABS for r in RUNGS] + [(f"K{k}d{d}", "z2") for k in (1, 3, 10, 30) for d in range(10)]
rung, lab = TASKS[int(sys.argv[1])]; tag = f"{rung}_{lab}"
F = np.load(f"{M64}/out/features.npz", allow_pickle=True); G = np.load(f"{R}/m72_chromhmm_direction/out/m72_features.npz", allow_pickle=True); B = np.load(f"{R}/m75_simple_binding_correlation/out/binding_counts.npz", allow_pickle=True); Q = np.load(f"{O}/panel_features.npz", allow_pickle=True)
TFS = F["tfs"].astype(str); assert (G["tfs"].astype(str) == TFS).all() and (B["tfs"].astype(str) == TFS).all(); OK = F["OK"]; Z = np.nan_to_num(F["Z"]).astype(float); FA = F["FA"]; PAN = Q["panel"].astype(str); own = Q["own"]
ti, gj = np.nonzero(OK & (np.abs(Z) >= 2) if lab == "dir" else OK); z = Z[ti, gj]
if lab == "z2": y, obj = (np.abs(z) >= 2).astype(int), "binary"
elif lab == "dir": y, obj = (z > 0).astype(int), "binary"
elif lab == "reg": y, obj = z, "regression"
else: S, _ = specific(np.nan_to_num(F["Z"]).astype(float)); y, obj = np.clip(np.nan_to_num(S[ti, gj]), -10, 10), "regression"
CO = []
def add(n, v): CO.append((n, np.asarray(v, np.float32)))
for k, n in ((6, "abc_sum"), (10, "signal_max")): add(n, FA[ti, gj, k])
npk = G["FC"][ti, gj, 4:8]; tot = npk.sum(1); add("linked_peaks", tot)
for k, w in enumerate(("1kb", "10kb", "50kb")): c = B["X"][ti, k, gj]; add(f"own_log_reads_{w}", np.log1p(c)); add(f"own_log_cpm_{w}", np.log2(c / B["reads"][ti] * 1e6 + 1))
for k, n in enumerate(G["at_names"].astype(str)): add(n, G["FAT"][ti, gj, k])
for k, c in enumerate("PERO"): add(f"peak_share_{c}", npk[:, k] / np.maximum(tot, 1)); add(f"abc_share_{c}", G["FC"][ti, gj, 8 + k])
if rung in ("C1", "S2A"):
    for k, w in enumerate(("1kb", "10kb", "50kb")): add(f"gene_atac_{w}", Q["atac"][gj, k])
    add("gene_atac_peaks", Q["atac_peaks"][gj])
    for k, n in enumerate(Q["chmm_names"].astype(str)): add(f"tss_state_{n}", Q["chmm"][gj, k])
if rung not in ("S1", "C1"):
    if rung[0] == "K": k, d = map(int, rung[1:].split("d")); sel = np.sort(np.random.default_rng(20261214 + 1000 * k + d).choice(79, k, replace=False))
    else: sel = np.arange(79)
    C, L = Q["C"], Q["L"]; o = own[ti]; ins = np.isin(o, sel); add("others_linked", L[sel].sum(0)[gj] - ins * L[o, gj]); add("others_log_reads", np.log1p(C[sel].sum(0)[gj] - ins * C[o, gj]))
    if rung != "C2":
        for q in sel: add(f"panel_cpm:{PAN[q]}", np.log2(C[q] / Q["reads"][q] * 1e6 + 1)[gj]); add(f"panel_link:{PAN[q]}", L[q][gj])
    if rung == "S3": n = (Q["partner"][own].astype(int) @ L.astype(int))[ti, gj]; add("partners_linked", n); add("any_partner_linked", n > 0); add("own_coordinated_link", Q["E"][o, gj]); add("panel_coordinated_links", Q["E"].sum(0)[gj])
names = [n for n, _ in CO]; X = np.column_stack([v for _, v in CO]); del CO; print(tag, "rows", len(y), "mean label", round(float(y.mean()), 4), "features", X.shape[1], flush=True)
tset = F["tf_set"][ti]; tfold = F["tf_fold"][ti]; cfold = F["chrom_fold"][gj]; DEV = tset == "development"; TST = tset == "heldout"
P = dict(objective=obj, learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=20261207, verbose=-1, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
def fit_predict(tr, vf, te):
    va = tr & (tfold == vf); trn = tr & ~va; m = lgb.train(P, lgb.Dataset(X[trn], y[trn]), 2000, valid_sets=[lgb.Dataset(X[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)]); bi = max(m.best_iteration, 1)
    m2 = lgb.train(P, lgb.Dataset(X[tr], y[tr]), bi); return m2.predict(X[te]), bi, m2.feature_importance("gain")
pred = np.full(len(y), np.nan); its, imp = [], []
for a in range(5):
    for b in range(5): te = DEV & (tfold == a) & (cfold == b); pred[te], bi, _ = fit_predict(DEV & (tfold != a) & (cfold != b), (a + 1) % 5, te); its.append(("dev", a, b, bi))
    print("TF fold", a, flush=True)
assert np.isfinite(pred[DEV]).all(); np.savez_compressed(f"{O}/fit/{tag}.npz", pred=pred.astype(np.float32))
for b in range(5): te = TST & (cfold == b); pred[te], bi, g = fit_predict(DEV & (cfold != b), 0, te); its.append(("test", -1, b, bi)); imp.append(g)
assert np.isfinite(pred).all(); its = pd.DataFrame(its, columns=["split", "tf_fold", "chrom_fold", "trees"]); its.to_csv(f"{O}/fit/{tag}_trees.tsv", sep="\t", index=False); print(its.trees.describe().to_string())
np.savez_compressed(f"{O}/fit/{tag}.npz", pred=pred.astype(np.float64), names=np.array(names), imp=np.array(imp), ti=ti, gj=gj); print("done")
