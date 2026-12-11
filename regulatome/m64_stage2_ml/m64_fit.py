# m64 (SPEC.md): Stage 2 fits. One task = (frame, rung, model). Dev: 5 TF folds x 5 chromosome folds (main) and 5 TF folds only; test: 20 split_v1 held-out TFs, once.
import sys, os, hashlib, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
B = "/work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml"
assert hashlib.sha256(open(f"{B}/tf_folds.tsv", "rb").read()).hexdigest() == open(f"{B}/tf_folds.tsv.sha256").read().split()[0]
TASKS = [(f, r, m) for f, rs in (("links", ["ABC", "ABC+R", "ABC+R+X", "R+X", "ABC+Rntc+X"]), ("allpairs", ["ABC", "ABC+R+X", "R+X"])) for r in rs for m in ("lgb", "enet")]
TASKS.append(("allpairs", "ABC+R", "lgb"))  # task 16, amendment 3
frame, rung, model = TASKS[int(sys.argv[1])]; LABEL = sys.argv[2] if len(sys.argv) > 2 else "z2"; assert LABEL in ("z2", "fc50i", "fc50ii", "fc125_centred"); print("task", frame, rung, model, "label", LABEL, flush=True)
F = np.load(f"{B}/out/features.npz", allow_pickle=True); NT, NG = F["OK"].shape
OK = F["OK"]; Zf = np.nan_to_num(F["Z"]); FA = F["FA"]
if LABEL == "z2": POS = OK & (np.abs(Zf) >= 2)
elif LABEL == "fc50i": POS = OK & ((F["LFC"] >= np.log2(1.5)) | (F["LFC"] <= -1.0))
elif LABEL == "fc125_centred":
    _m = np.array([np.median(F["LFC"][i, OK[i]]) for i in range(NT)]); POS = OK & (np.abs(F["LFC"] - _m[:, None]) >= np.log2(1.25)); assert int(POS.sum()) == 98222, int(POS.sum())
else: POS = OK & (np.abs(F["LFC"]) >= np.log2(1.5))
LINK = FA[:, :, 0] > 0
ROW = OK & LINK if frame == "links" else OK; ti, gj = np.nonzero(ROW); y = POS[ti, gj].astype(int)
blocks = []
if "ABC" in rung: blocks.append(FA[ti, gj, :])
if "+R+" in rung or rung.endswith("+R") or rung.startswith("R+"): blocks.append(np.column_stack([F["r_ext"][gj], F["tf_ext"][ti]]))
if "Rntc" in rung: blocks.append(np.column_stack([F["r_ntc"][gj], F["tf_ntc"][ti]]))
if rung.endswith("+X"): blocks.append(F["XX"][gj])
Xm = np.column_stack(blocks).astype(np.float32); print("rows", len(y), "positives", int(y.sum()), "features", Xm.shape[1], flush=True)
tset = F["tf_set"][ti]; tfold = F["tf_fold"][ti]; cfold = F["chrom_fold"][gj]; DEV = tset == "development"; TST = tset == "heldout"
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=20261207, verbose=-1, num_threads=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
def fit_predict(tr, va_tfold, te):
    """tr, te: row masks; inner validation = training rows whose TF fold == va_tfold."""
    va = tr & (tfold == va_tfold); trn = tr & ~va
    if model == "lgb":
        m = lgb.train(P, lgb.Dataset(Xm[trn], y[trn]), 2000, valid_sets=[lgb.Dataset(Xm[va], y[va])], callbacks=[lgb.early_stopping(50, verbose=False)])
        bi = max(m.best_iteration, 1); m2 = lgb.train(P, lgb.Dataset(Xm[tr], y[tr]), bi); return m2.predict(Xm[te]), bi
    T = lambda a: np.sign(a) * np.log1p(np.abs(a)); sc = StandardScaler().fit(T(Xm[tr])); A = np.nan_to_num(sc.transform(T(Xm[tr]))); At = np.nan_to_num(sc.transform(T(Xm[te])))
    m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=0.1, max_iter=300, random_state=20261207).fit(A, y[tr]); return m.predict_proba(At)[:, 1], 0
dev_main = np.full(len(y), np.nan); dev_tf = np.full(len(y), np.nan); test = np.full(len(y), np.nan); its = []
for a in range(5):
    for b in range(5):
        tr = DEV & (tfold != a) & (cfold != b); te = DEV & (tfold == a) & (cfold == b)
        if te.sum() == 0: continue
        p, bi = fit_predict(tr, (a + 1) % 5, te); dev_main[te] = p; its.append(("main", a, b, bi))
    tr = DEV & (tfold != a); te = DEV & (tfold == a); p, bi = fit_predict(tr, (a + 1) % 5, te); dev_tf[te] = p; its.append(("tf_only", a, -1, bi))
    print("TF fold", a, "done", flush=True)
for b in range(5):
    tr = DEV & (cfold != b); te = TST & (cfold == b); p, bi = fit_predict(tr, 0, te); test[te] = p; its.append(("test", -1, b, bi))
assert np.isfinite(dev_main[DEV]).all() and np.isfinite(dev_tf[DEV]).all() and np.isfinite(test[TST]).all()
tag = f"{frame}_{rung.replace('+', '_')}_{model}" + ("" if LABEL == "z2" else f"_{LABEL}")
np.savez_compressed(f"{B}/out/pred_{tag}.npz", ti=ti, gj=gj, dev_main=dev_main, dev_tf=dev_tf, test=test)
pd.DataFrame(its, columns=["split", "tf_fold", "chrom_fold", "trees"]).to_csv(f"{B}/out/trees_{tag}.tsv", sep="\t", index=False); print("done", tag, flush=True)
