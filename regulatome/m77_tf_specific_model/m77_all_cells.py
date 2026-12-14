# m77 amendment 2 (SPEC.md): the panel-gain fits and readouts on the all-cell benchmark. Same code, 63 TFs, folds and settings as the top 25 % run; output in out/all_cells.
import sys, os, types
what = sys.argv[1]; sys.argv = [sys.argv[0]] + sys.argv[2:]
SWAP = '''
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); p8 = list(M8["tfs"].astype(str)); q8 = [p8.index(t) for t in F["tfs"].astype(str)]; F = {x: F[x] for x in F.files}; assert (M8["genes"].astype(str) == F["genes"].astype(str)).all(); F["Z"] = M8["Z"][q8].astype(float); F["OK"] = M8["OK"][q8]; OW = f"{O}/all_cells"; os.makedirs(f"{OW}/fit", exist_ok=True)
'''
def out(s):
    for a in ("{O}/fit", "{O}/panel_eval", "{O}/panel_gain", "{O}/matrix_{r}"): s = s.replace(a, a.replace("{O}", "{OW}"))
    return s
m = types.ModuleType("m77_stats"); s = open("m77_stats.py").read(); k = s.index('F = np.load('); e = s.index('; TFS = F["tfs"]', k); exec(compile("import os\n" + s[:e] + SWAP + s[e + 2:], "m77_stats.py", "exec"), m.__dict__); sys.modules["m77_stats"] = m
s = out(open(f"m77_panel_{what}.py").read())
if what == "fit": k = s.index('TFS = F["tfs"]'); s = s[:k] + SWAP.lstrip() + s[k:]
else: assert "assert POS.sum() == 63954" in s; s = s.replace("assert POS.sum() == 63954", 'print("targets on all cells", int(POS.sum()))')
exec(compile(s, f"m77_panel_{what}.py", "exec"))
