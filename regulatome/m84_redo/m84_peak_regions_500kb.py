# m84 (SPEC.md, "Added: own peaks as the only regions, up to 500 kb"): the 2 Mb build with a 500 kb limit, no figure.
src_5 = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_peak_regions_2mb.py").read()
for a_5, b_5 in (("LIM = 2e6", "LIM = 5e5"), ("_2mb", "_500kb"), ("within 2 Mb", "within 500 kb")): assert a_5 in src_5, a_5; src_5 = src_5.replace(a_5, b_5)
assert src_5.count("\nexec(src_p)") == 1; src_5 = src_5.replace("\nexec(src_p)", '\nk_ = src_p.index("\\n    import matplotlib; matplotlib.use"); src_p = src_p[:k_].replace("min(NC, 12)", "min(NC, 24)") + "\\n    print(\'done\')\\n"\nexec(src_p)'); exec(src_5)
