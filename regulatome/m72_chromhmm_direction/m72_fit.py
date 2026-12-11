# m72 (SPEC.md) part C: Stage 2 without RNA-seq. One task = (rung, frame/label). m64 LightGBM settings, folds and seed unchanged.
import sys, os, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m72_chromhmm_direction"; M64 = f"{R}/m64_stage2_ml"
assert hashlib.sha256(open(f"{M64}/tf_folds.tsv", "rb").read()).hexdigest() == open(f"{M64}/tf_folds.tsv.sha256").read().split()[0]
RUNGS = ["ABC", "ABC+CHMM", "ABC+ATAC+CHMM", "ABC+ATAC+CHMM+K27"]; LABS = ["links_z2", "links_z3", "allpairs_z2", "allpairs_z3", "dir_z2", "dir_z3"]
TASKS = [(r, l) for r in RUNGS for l in LABS]; rung, lab = TASKS[int(sys.argv[1])]; print("task", rung, lab, flush=True)
F = np.load(f"{M64}/out/features.npz", allow_pickle=True); G = np.load(f"{B}/out/m72_features.npz", allow_pickle=True); assert list(F["tfs"]) == list(G["tfs"])
OK = F["OK"]; Zf = np.nan_to_num(F["Z"]); AZ = np.abs(Zf); FA = F["FA"]; LINK = (FA[:, :, 0] > 0) & OK; cut = 3 if lab.endswith("z3") else 2; T = OK & (AZ >= cut)
if lab.startswith("links"): ROW = LINK; YM = T
elif lab.startswith("allpairs"): ROW = OK; YM = T
else: ROW = LINK & T; YM = Zf > 0
ti, gj = np.nonzero(ROW); y = YM[ti, gj].astype(int)
blocks = [FA[ti, gj, :]]
if "CHMM" in rung: blocks.append(G["FC"][ti, gj, :])
if "ATAC" in rung: blocks.append(G["FAT"][ti, gj, :])
if "K27" in rung: blocks.append(G["FK"][ti, gj, :])
Xm = np.column_stack(blocks).astype(np.float32); print("rows", len(y), "positives", int(y.sum()), "features", Xm.shape[1], flush=True)
tset = F["tf_set"][ti]; tfold = F["tf_fold"][ti]; cfold = F["chrom_fold"][gj]; DEV = tset == "development"; TST = tset == "heldout"
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=20261207, verbose=-1, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
def fit_predict(tr, va_tfold, te):
    va = tr & (tfold == va_tfold); trn = tr & ~va
    m = lgb.train(P, lgb.Dataset(Xm[trn], y[trn]), 2000, valid_sets=[lgb.Dataset(Xm[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
    bi = max(m.best_iteration, 1); m2 = lgb.train(P, lgb.Dataset(Xm[tr], y[tr]), bi); return m2.predict(Xm[te]), bi
dev = np.full(len(y), np.nan); test = np.full(len(y), np.nan); its = []
for a in range(5):
    for b in range(5):
        tr = DEV & (tfold != a) & (cfold != b); te = DEV & (tfold == a) & (cfold == b)
        if te.sum() == 0: continue
        p, bi = fit_predict(tr, (a + 1) % 5, te); dev[te] = p; its.append(("dev", a, b, bi))
    print("TF fold", a, "done", flush=True)
assert np.isfinite(dev[DEV]).all()
tag = f"{lab}_{rung.replace('+', '_')}"
np.savez_compressed(f"{B}/out/pred_{tag}.npz", ti=ti, gj=gj, dev=dev, test=test)  # dev written first; test added below
for b in range(5):
    tr = DEV & (cfold != b); te = TST & (cfold == b); p, bi = fit_predict(tr, 0, te); test[te] = p; its.append(("test", -1, b, bi))
assert np.isfinite(test[TST]).all()
np.savez_compressed(f"{B}/out/pred_{tag}.npz", ti=ti, gj=gj, dev=dev, test=test)
pd.DataFrame(its, columns=["split", "tf_fold", "chrom_fold", "trees"]).to_csv(f"{B}/out/trees_{tag}.tsv", sep="\t", index=False); print("done", tag, flush=True)
