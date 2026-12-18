# m84 (SPEC.md, "Added: own peaks as the only regions, up to 500 kb"): the imputed build with a 500 kb limit.
src_5 = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_peak_regions_imputed.py").read()
for a_5, b_5 in (('DI = {"100 kb": 1e5, "2 Mb": 2e6}', 'DI = {"500 kb": 5e5}'), ("lists_peak_regions_imputed.npz", "lists_peak_regions_imputed_500kb.npz"), ("counts_peak_regions_imputed.tsv", "counts_peak_regions_imputed_500kb.tsv"), ("min(NC, 12)", "min(NC, 20)")): assert src_5.count(a_5) == 1, a_5; src_5 = src_5.replace(a_5, b_5)
exec(src_5)
