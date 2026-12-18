# m84 (SPEC.md, "Added: own peaks as the only regions, up to 2 Mb, and the imputed data"): m84_peak_regions_100kb.py with a 2 Mb limit.
src_p = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_peak_regions_100kb.py").read()
for a_, b_n, n_ in (("LIM = 1e5", "LIM = 2e6", 1), ("lists_peak_regions_100kb", "lists_peak_regions_2mb", 1), ("links_peak_regions_100kb", "links_peak_regions_2mb", 1), ("links_from_own_peaks_100kb", "links_from_own_peaks_2mb", 1), ("linked_genes_own_peaks_100kb", "linked_genes_own_peaks_2mb", 1), ("Links within 100 kb,", "Links within 2 Mb,", 1), ("region with activity within 100 kb, without", "region with activity within 2 Mb, without", 1), ("single active region within 100 kb", "single active region within 2 Mb", 1), ('median_distance_of_nearest_link=np.median(near[m]) if m.any() else np.nan)', 'median_distance_of_nearest_link=np.median(near[m]) if m.any() else np.nan, genes_best_link_over_100kb=best_far(g[kt], sh[kt], E["d"][kt]))', 1), ("median_distance=md(", "genes_best_link_over_100kb=int(z.genes_best_link_over_100kb.sum()), best_link_over_100kb_pct=100 * z.genes_best_link_over_100kb.sum() / max(z.linked_genes.sum(), 1), median_distance=md(", 1), ('"linked_through_own_promoter_pct", "earlier_100kb"', '"linked_through_own_promoter_pct", "genes_best_link_over_100kb", "earlier_100kb"', 1)): assert src_p.count(a_) == n_, (a_, src_p.count(a_)); src_p = src_p.replace(a_, b_n)
i_ = src_p.index('    for v in VN: df = {t:'); j_ = src_p.index("    D = pd.DataFrame([r for x in RS"); src_p = src_p[:i_] + src_p[j_:]
src_p = src_p.replace("def one(a_):", '''def best_far(g, s, d):
    if not len(g): return 0
    o = np.lexsort((d, -s, g)); f = np.r_[True, g[o][1:] != g[o][:-1]]; return int((d[o][f] > 1e5).sum())
def one(a_):''')
exec(src_p)
