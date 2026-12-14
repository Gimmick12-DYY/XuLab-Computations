# m84 (SPEC.md): binding counts near each TSS for the 77 TFs (m75 code, no cell splits). Does not depend on the links.
import sys; R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m75_simple_binding_correlation/m75_binding.py").read()
for a, b in (('O = f"{R}/m75_simple_binding_correlation/out"', 'O = f"{R}/m84_redo/out"'), ("NS = 20", "NS = 0"), ('f"{R}/m64_stage2_ml/out/features.npz"', 'f"{R}/m84_redo/out/own/features.npz"')): assert s.count(a) == 1, a; s = s.replace(a, b)
exec(compile(s, "m75_binding.py", "exec"))
import numpy as np; B = np.load(f"{R}/m84_redo/out/binding_counts.npz", allow_pickle=True); M = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); assert (B["tfs"].astype(str) == M["tfs"].astype(str)).all() and (B["X"][:, 1] == M["reads_10kb"]).all() and (B["X"][:, 2] == M["reads_50kb"]).all() and (B["reads"] == M["reads"]).all(); print("counts equal m82")
