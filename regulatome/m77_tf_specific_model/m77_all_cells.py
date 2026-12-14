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
elif what == "plots":
    def r(a, b):
        global s
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    r("from m77_stats import O, TFS", "from m77_stats import O, OW, TFS"); r('PL = f"{os.path.dirname(O)}/plots"', 'PL = f"{os.path.dirname(O)}/plots_all_cells"')
    r('ax[1].legend(frameon=False, fontsize=S["tk"], loc="upper right"); save(f, "panel_gain_pr', 'ax[1].legend(frameon=False, fontsize=S["tk"], loc="lower right"); save(f, "panel_gain_pr')
    r('E[f"pr|{sn}|{r}|pooled"]', 'E[f"pr|{sn}|{r}|per TF"]')   # top genes of each TF: pooled ranking mixes TFs with very different numbers of responders
    r('("AP_pooled", "precision_at_recall10"), ("Average precision (%)", "Precision at 10% recall (%)")', '("AP_mean_per_TF",) * 2, ("Average precision per TF (%)",) * 2'); r('for sn, col, lb in (("dev", "#B9B4A6", "Development TFs"), ("test", "#D98C1F", "Test TFs")): q', 'for sn, col, lb in ((("dev", "#8F8A7C", "Development TFs (43)"),) if a is ax[0] else (("test", "#D98C1F", "Test TFs (20)"),)): q')
    r('ax[0].legend(frameon=False, fontsize=S["tk"], loc="best"); save(f, "panel_gain_curve", m)', '[(a.set_title(t, fontsize=S["fs"]), a.set_ylim(lo, lo + .45)) for a, t, lo in zip(ax, ("Development TFs (43)", "Test TFs (20)"), (6.95, 6.25))]; f.subplots_adjust(top=.9); save(f, "panel_gain_curve", m)')
else: assert "assert POS.sum() == 63954" in s; s = s.replace("assert POS.sum() == 63954", 'print("targets on all cells", int(POS.sum()))')
exec(compile(s, f"m77_panel_{what}.py", "exec"))
