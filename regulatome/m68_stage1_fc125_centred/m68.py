# m68 (SPEC.md): Stage 1 table on the centred 1.25x fold-change benchmark.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
B = f"{R}/m68_stage1_fc125_centred"; O = f"{B}/out"; os.makedirs(O, exist_ok=True); NT = len(TFS)
med = np.array([np.median(LFC[i, OK[i]]) for i in range(NT)]); C = LFC - med[:, None]; C[~OK] = 0
UP = OK & (C >= np.log2(1.25)); DN = OK & (C <= -np.log2(1.25)); T = UP | DN; L = CUR & OK
n_ = T.sum(1); ib = int((L & T).sum())
print("check: targets", int(T.sum()), "median per TF", np.median(n_), "in both", ib, flush=True)
assert int(T.sum()) == 98222 and np.median(n_) == 1368 and ib == 24988, "does not reproduce m67 sheet C"
FO = pd.read_csv(f"{R}/m64_stage2_ml/tf_folds.tsv", sep="\t").set_index("tf").reindex(TFS); assert FO["set"].notna().all()
SETS = {"all 63 TFs": np.ones(NT, bool), "development (43 TFs)": (FO["set"] == "development").values, "held-out test (20 TFs)": (FO["set"] == "heldout").values}
assert SETS["development (43 TFs)"].sum() == 43 and SETS["held-out test (20 TFs)"].sum() == 20
rows = []
for sn, m in SETS.items():
    for d, X in (("either (up >= 1.25x or down <= 1/1.25x, centred)", T), ("up only", UP), ("down only", DN)):
        Xm = X[m]; Lm = L[m]; nn = Xm.sum(1); b = int((Lm & Xm).sum())
        rows.append({"TF set": sn, "direction": d, "TFs": int(m.sum()), "TFs with links": int((Lm.sum(1) > 0).sum()), "targets": int(Xm.sum()), "targets per TF median": float(np.median(nn)), "targets per TF min-max": f"{int(nn.min())}-{int(nn.max())}",
                     "our links": int(Lm.sum()), "in both": b, "precision %": 100 * b / max(Lm.sum(), 1), "recall %": 100 * b / max(Xm.sum(), 1),
                     "share of all pairs that are targets %": 100 * Xm.sum() / OK[m].sum(), "share of all pairs that are linked %": 100 * Lm.sum() / OK[m].sum()})
S = pd.DataFrame(rows)
P = pd.DataFrame({"TF": TFS, "set": FO["set"].values, "median fold change (centring factor)": 2 ** med, "genes tested": OK.sum(1), "targets": n_, "targets up": UP.sum(1), "targets down": DN.sum(1), "linked genes": L.sum(1), "in both": (L & T).sum(1)})
P["precision %"] = np.where(P["linked genes"] > 0, 100 * P["in both"] / P["linked genes"].clip(lower=1), np.nan); P["recall %"] = 100 * P["in both"] / P["targets"].clip(lower=1)
P["share of genes that are targets %"] = 100 * P["targets"] / P["genes tested"]
with pd.ExcelWriter(f"{O}/stage1_fc125_centred_table.xlsx") as w:
    pd.DataFrame({"README": ["Perturb-seq benchmark (user choice 2026-12-09): centred fold change >= 1.25 or <= 1/1.25.", "FC = (knockdown top-25% sgRNA cells mean CP10k + 0.1) / (GEM-weighted control mean CP10k + 0.1), log2 averaged over units; centred = divided by the TF's median FC over its 11,228 tested genes; own gene removed.",
                  "Stage 1 links: lab MACS2 peaks q <= 0.05, promoter + ABC + 10 kb (183,470 links).", "precision = in both / links; recall = in both / targets.", "development / held-out = split_v1 (m64 tf_folds.tsv)."]}).to_excel(w, sheet_name="README", index=False)
    S.to_excel(w, sheet_name="summary", index=False); P.to_excel(w, sheet_name="per_TF", index=False)
np.savez_compressed(f"{O}/label_fc125_centred.npz", target=T, up=UP, down=DN, tfs=np.asarray(TFS), median_log2fc=med)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30); print(S.round(3).to_string(index=False)); print(P.round(3).to_string(index=False)); print("done")
