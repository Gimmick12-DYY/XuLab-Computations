# m84 amendment 3 (SPEC.md), step 4: CV of fold change across genes, linked beside plain random genes. m83 code, new link source and output folders.
import sys, os; R = "/work/users/d/y/dyy12/XuLab/regulatome"; _W = f"{R}/m84_redo/out/own_top1000/cv"; _P = f"{R}/m84_redo/plots/own_top1000/cv"; os.makedirs(_W, exist_ok=True); os.makedirs(_P, exist_ok=True); s = open(f"{R}/m83_cv_before_after/m83_cv.py").read()
for a, b, n in (('f"{B}/plots', f'f"{_P}', 2), ('f"{B}/out/cv_before_after_', f'f"{_W}/cv_before_after_', 1), ("def links(s):\n", 'def links(s):\n    if s.startswith("m84:"): return (np.load(f"{R}/m84_redo/out/{s[4:]}/features.npz", allow_pickle=True)["FA"][:, :, 0] > 0) & OK\n', 1)): assert s.count(a) == n, (a, s.count(a)); s = s.replace(a, b)
sys.argv = ["x", "top1000", "Own binding, top 1,000=m84:own_top1000", "Current ABC, top 1,000=m84:current_top1000"]
exec(compile(s, "m83_cv.py", "exec"))
