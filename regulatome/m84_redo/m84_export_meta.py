# m84 (SPEC.md, "Perturb-seq workbook"), step 1, snapatac2 env: cells, lanes and guide pairs per knocked-down TF.
import numpy as np, pandas as pd
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("Z0, F0, C0 = both_(")]; exec(s)
T8 = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["tfs"].astype(str); tfc = np.array([AL.get(g, g) for g in gt]); rows = []
for t in T8: ix = np.flatnonzero(tfc == t); rows.append(dict(TF=t, knocked_down_genes=", ".join(sorted(set(gt[ix]))), cells=len(ix), lanes=len(np.unique(gem[ix])), guide_pairs=len(set(zip(gt[ix], gp[ix])))))
pd.DataFrame(rows).to_csv(f"{R}/m84_redo/out/perturbseq_export/per_tf_cells.tsv", sep="\t", index=False); print("control cells", sum(int(n) for n in Na), "lanes", nf); print("done")
