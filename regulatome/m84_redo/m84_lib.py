# m84 (SPEC.md): run an existing step script on one link set. Paths are swapped in memory; every swap must hit exactly the expected number of times.
import os, sys, types; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
R = "/work/users/d/y/dyy12/XuLab/regulatome"; LK = os.environ["M84_LINKS"]; W = f"{R}/m84_redo/out/{LK}"; P = f"{R}/m84_redo/plots/{LK}"; FEAT = f"{W}/features.npz"; CNT = f"{R}/m84_redo/out/binding_counts.npz"; assert os.path.exists(FEAT), FEAT
def load(f, reps, cut=None):
    s = open(f"{R}/{f}").read()
    if cut: s = s[:s.index(cut)]
    for a, b, n in reps: assert s.count(a) == n, (f, s.count(a), a); s = s.replace(a, b)
    return s
CHECK = os.environ.get("M84_CHECK") == "1"  # only test the swaps and the syntax
def run(s, name, **g):
    c = compile(s, name, "exec")
    if CHECK: print("checked", name); return
    exec(c, {"__name__": "__main__", "LK": LK, "W": W, "P": P, "FEAT": FEAT, "CNT": CNT, **g})
