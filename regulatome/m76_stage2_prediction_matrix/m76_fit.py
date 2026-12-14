# m76 (SPEC.md): task 0 = m72 direction model (up = 1, trained on linked responders) applied to all linked genes; task 1 = regression of signed z on linked genes.
import sys, os, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m76_stage2_prediction_matrix"; M64 = f"{R}/m64_stage2_ml"; M72 = f"{R}/m72_chromhmm_direction/out"
assert hashlib.sha256(open(f"{M64}/tf_folds.tsv", "rb").read()).hexdigest() == open(f"{M64}/tf_folds.tsv.sha256").read().split()[0]
task = ["dir", "reg"][int(sys.argv[1])]; F = np.load(f"{M64}/out/features.npz", allow_pickle=True); G = np.load(f"{M72}/m72_features.npz", allow_pickle=True); assert list(F["tfs"]) == list(G["tfs"])
OK = F["OK"]; Z = np.nan_to_num(F["Z"]); FA = F["FA"]; LINK = (FA[:, :, 0] > 0) & OK; ti, gj = np.nonzero(LINK); z = Z[ti, gj].astype(float)
X = np.column_stack([FA[ti, gj, :], G["FC"][ti, gj, :], G["FAT"][ti, gj, :]]).astype(np.float32)
if task == "dir": USE = np.abs(z) >= 2; y = (z > 0).astype(int); obj = "binary"
else: USE = np.ones(len(z), bool); y = z; obj = "regression"
tset = F["tf_set"][ti]; tfold = F["tf_fold"][ti]; cfold = F["chrom_fold"][gj]; DEV = tset == "development"; TST = tset == "heldout"; print(task, "training rows", int(USE.sum()), "scored rows", len(z), "features", X.shape[1], flush=True)
P = dict(objective=obj, learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=20261207, verbose=-1, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
def fit_predict(tr, vf, te):
    tr = tr & USE; va = tr & (tfold == vf); trn = tr & ~va; m = lgb.train(P, lgb.Dataset(X[trn], y[trn]), 2000, valid_sets=[lgb.Dataset(X[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = max(m.best_iteration, 1); return lgb.train(P, lgb.Dataset(X[tr], y[tr]), bi).predict(X[te]), bi
pred = np.full(len(z), np.nan); its = []
for a in range(5):
    for b in range(5): te = DEV & (tfold == a) & (cfold == b); pred[te], bi = fit_predict(DEV & (tfold != a) & (cfold != b), (a + 1) % 5, te); its.append(("dev", a, b, bi))
for b in range(5): te = TST & (cfold == b); pred[te], bi = fit_predict(DEV & (cfold != b), 0, te); its.append(("test", -1, b, bi))
assert np.isfinite(pred).all(); its = pd.DataFrame(its, columns=["split", "tf_fold", "chrom_fold", "trees"]); print(its.trees.describe().to_string())
if task == "dir":
    D = np.load(f"{M72}/pred_dir_z2_ABC_ATAC_CHMM.npz"); s = np.where(np.isfinite(D["dev"]), D["dev"], D["test"]); assert (D["ti"] == ti[USE]).all() and (D["gj"] == gj[USE]).all(); d = np.abs(s - pred[USE]).max(); print("max difference from the saved m72 scores", d); assert d < 1e-6
np.savez_compressed(f"{B}/out/pred_{task}.npz", ti=ti, gj=gj, pred=pred); its.to_csv(f"{B}/out/trees_{task}.tsv", sep="\t", index=False); print("done")
