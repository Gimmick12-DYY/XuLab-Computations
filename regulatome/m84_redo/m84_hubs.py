# m84 amendment 3 (SPEC.md), step 9: hubs | edges | audit | fig. m81 code on the top-1,000 lists; own binding and current ABC.
import sys, os, shutil; what = sys.argv[1]; sys.argv = ["x"]; _R = "/work/users/d/y/dyy12/XuLab/regulatome"; _M = f"{_R}/m81_tf_abc"; _W = f"{_R}/m84_redo/out/own_top1000/hubs"; _P = f"{_R}/m84_redo/plots/own_top1000/hubs"; _S = f"{_W}/se_hub"; os.makedirs(_S, exist_ok=True); os.makedirs(_P, exist_ok=True); XL = f"{_W}/hub_overlap_top1000.xlsx"; NPZ = f"{_R}/m84_redo/out/own_top1000/links_npz"
def get(f, reps):
    s = open(f"{_M}/{f}").read()
    for a, b, n in reps: assert s.count(a) == n, (f, s.count(a), a); s = s.replace(a, b)
    return compile(s, f, "exec")
import numpy as np
KO, KC = [np.load(f"{_R}/m84_redo/out/{k}_top1000/keep.npz", allow_pickle=True)["keep"] for k in ("own", "current")]
XLR = ('f"{O}/tf_abc_hub_overlap.xlsx"', "XL", 1); FLT = "k_ = KC[a][g]; g, st_, en_, pr = g[k_], st_[k_], en_[k_], pr[k_]"
if what == "hubs": exec(get("m81_hubs.py", [XLR, ("for nm in SETN:", "for nm in (SETN[0], SETN[2]):", 2), ("""f"{O}/links/{t}.{'E-peak' if nm == SETN[0] else 'E-atac'}.A-own.npz\"""", 'f"{NPZ}/{t}.npz"', 1), ('D["E-peak A-own|LS"][:, 1, 1]', "KO", 1), ("SETN[2]: L1}", "SETN[2]: KC}", 1), ('            if miss: print("current links, genes that differ", t, miss)', f'            if miss: print("current links, genes that differ", t, miss)\n            {FLT}', 1)]))
elif what == "edges": exec(get("m81_hub_edges_hic.py", [XLR, ("""f"{O}/links/{t}.{'E-peak' if nm == SETN[0] else 'E-atac'}.A-own.npz\"""", 'f"{NPZ}/{t}.npz"', 1), ("    return g, st_, en_, pr\n", f"    {FLT}\n    return g, st_, en_, pr\n", 1)]))
elif what == "audit":
    for f in ("edges", "regions", "genes"): shutil.copy(f"{_M}/out/se_hub_fig/{f}.tsv", f"{_S}/{f}.tsv")
    exec(get("m81_se_hub_audit.py", [XLR, ('OF = f"{O}/se_hub_fig"', "OF = _S", 1), ('f"{O}/links/{t}.E-peak.A-own.npz"', 'f"{NPZ}/{t}.npz"', 1)]))
else: exec(get("m81_se_hub_fig_hic.py", [('D = B / "out/se_hub_fig"; PL = B / "plots"', "D = Path(_S); PL = Path(_P)", 1)]))
