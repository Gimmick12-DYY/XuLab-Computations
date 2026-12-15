# m84 (SPEC.md, "Fold change distribution"), step 1, snapatac2 env: the fold changes of the 10 control-cell draws of m84_target_rules_build.py (counts only were kept there), and each TF's fold change of its own gene.
import os, numpy as np
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m84_redo/m84_target_rules_build.py").read(); s = s[:s.index("RP = {r: np.zeros")]
def rep1(a, b):
    global s
    assert s.count(a) == 1, a; s = s.replace(a, b)
RAW, KF = [], []; rep1("    M[own] = np.nan; return M\n", "    RAW.append(M.copy()) if len(RAW) < 2 else None; M[own] = np.nan; return M\n"); rep1("    z, f, _ = both_(U, draw)\n", "    z, f, cb = both_(U, draw); KF.append((f[ti], z[ti], cb[ti]))\n"); exec(s)
D = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); assert (np.array([CH[r] for r in RULES]) == D["chance"]).all() and (np.abs(F0[ti] - D["lfc"])[OK] < 1e-5).all(); print("draws equal the saved counts")
ug = list(np.array(UG).astype(str)); a, b = RAW; kd = np.array([a[P79.index(t), ug.index(t)] if t in ug else np.nan for t in T8]); ct = np.array([b[P79.index(t), ug.index(t)] if t in ug else np.nan for t in T8])
ce = {}; [ce.setdefault(AL.get(k[0], k[0]), []).append(len(v)) for k, v in U.items()]; P = f"{R}/m84_redo/out/fold_change_distribution"; os.makedirs(P, exist_ok=True)
np.savez_compressed(f"{P}/control_draws.npz", tfs=np.array(T8), genes=np.array(ug), lfc=np.array([x[0] for x in KF]).astype(np.float32), z=np.array([x[1] for x in KF]).astype(np.float32), own_kd=kd, own_control=ct, cells=np.array([sum(ce[t]) for t in T8])); print("done")
