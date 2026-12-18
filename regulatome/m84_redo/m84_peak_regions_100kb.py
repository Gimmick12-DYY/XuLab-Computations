# m84 (SPEC.md, "Added: links from the TF's own peaks within 100 kb"): peaks of the TF as the only regions, activity sqrt(binding x mark), 100 kb.
src_sb = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_strength_build.py").read(); exec(src_sb[:src_sb.index("def lists(")]); src_hb = open(f"{R}/m84_redo/m84_histone_build.py").read(); exec(src_hb[src_hb.index("def marks(f):"):src_hb.index("def elements(t):")])
OB = f"{R}/m84_redo/out/binding_histone"; PI = f"{R}/m84_redo/plots/binding_histone"; FM = {"ac": f"{R}/m2b_abc_k27ac/inputs/h3k27ac_hek293t_srx18002015_16.tagAlign.gz", "me3": f"{R}/m84_redo/out/histone_variants/inputs/h3k27me3_hek293t_gse293622.tagAlign.gz"}; LIM = 1e5
REP = ["EZH2", "MTF2", "PCGF6", "RBBP4", "RBBP7", "SETDB1", "HP1"]; SN = {"chip": "ChIP-seq", "own": "ours, q 0.05", "std": "ours, p 1e-5 and q 1e-2"}; VN = {"ac": "x H3K27ac", "me3": "x H3K27me3"}; Z1 = np.load(f"{OB}/lists_100kb.npz", allow_pickle=True); Z0 = {**{k: v for k, v in np.load(f"{OB}/lists.npz", allow_pickle=True).items() if "|" in k}, **{k: v for k, v in np.load(f"{OB}/lists_standard_peaks.npz", allow_pickle=True).items() if "|" in k}}; Z1 = {k: Z1[k] for k in Z1.files if "|" in k}
def regions(c, p):
    mc, ms, me = [], [], []
    for ch in CHS:
        x = np.sort(np.maximum(np.asarray(p, np.int64)[c == ch] - 250, 0))
        if len(x): i = np.flatnonzero(np.r_[True, x[1:] > np.maximum.accumulate(x + 500)[:-1]]); mc.append(np.repeat(ch, len(i))); ms.append(x[i]); me.append(np.r_[x[i[1:] - 1], x[-1:]] + 500)
    if not mc: return None
    mc, ms, me = map(np.concatenate, (mc, ms, me)); g, e, d, h = pairs(mc, (ms + me) / 2); C = contact(g, d, h); n = np.abs(d) <= LIM; g, e, d, C = g[n], e[n], np.abs(d[n]), C[n]; slf = (ms[e] - 250 < TS[g]) & (me[e] + 250 > TS[g]); pe = np.zeros(len(mc), bool)
    for ch in CHS: m = np.flatnonzero(mc == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, me[m], "left") > np.searchsorted(x + 500, ms[m], "right")
    return dict(c=mc, s=ms, e=me, g=g, el=e, d=d, C=C, slf=slf, pe=pe, keep=slf | ~pe[e])
def one(a_):
    t, src = a_; i = TFS.index(t); c, p = np.array([], str), np.array([], np.int64); S = None
    if src == "chip": fs, kd = ([GA_[t][1]], GA_[t][2]) if t in GA_ else (GB_[t][0], "narrow"); S = [peaks(f, kd) for f in fs]; c, p = np.concatenate([x[0] for x in S]), np.concatenate([x[1] for x in S])
    else:
        f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"
        if os.path.exists(f) and os.path.getsize(f): P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 7, 8, 9]); P = P[(P[7] > 5) & (P[8] > 2)] if src == "std" else P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values
    E = regions(c, p); out, rows, LK = {}, [], []
    if E is not None:
        if src == "chip": a = peak_activity(E, S)
        else: X, n = ends(f"{FR}/TF.{t}.bed.gz"); a = cnt(X, E["c"], E["s"], E["e"]) / n * 1e6
        g, e = E["g"], E["el"]
    for v in ("ac", "me3"):
        m = np.zeros(nG, bool); q = dict(TF=t, binding=SN[src], activity=VN[v], peaks=len(c), regions=0, links=0)
        if E is not None:
            K = rpm(v, E["c"], E["s"], E["e"]); act = np.sqrt(a * K); w = act[e] * E["C"]; S_ = np.bincount(g, w, nG); sh = w / np.where(S_[g] > 0, S_[g], 1); cand = E["keep"] & (w > 0); k = cand & (sh >= .02); m[g[k]] = True; m &= OK[i]; anyg = np.zeros(nG, bool); anyg[g[cand]] = True; anyg &= OK[i]; nr = np.bincount(g, w > 0, nG)[m]; kt = k & OK[i][g]; nl = np.bincount(g[kt], minlength=nG)[m]; near = np.full(nG, np.inf); np.minimum.at(near, g[kt], E["d"][kt]); own = np.zeros(nG, bool); own[g[kt & E["slf"]]] = True
            q.update(regions=len(a), regions_without_mark_reads=int((act == 0).sum()), regions_in_promoters=int(E["pe"].sum()), regions_that_link=len(np.unique(e[kt])), links=int(kt.sum()), linked_genes=int(m.sum()), tested_genes=int(OK[i].sum()), linked_pct=100 * m.sum() / OK[i].sum(), genes_with_any_active_region=int(anyg.sum()), linked_genes_with_one_region_pct=100 * (nr == 1).mean() if m.any() else np.nan, links_per_linked_gene=nl.mean() if m.any() else np.nan, linked_through_own_promoter_pct=100 * own[m].mean() if m.any() else np.nan, median_distance_of_nearest_link=np.median(near[m]) if m.any() else np.nan)
            LK.append(pd.DataFrame(dict(TF=t, binding=SN[src], activity=VN[v], gene=np.array(UG)[g[kt]], chrom=E["c"][e[kt]], start=E["s"][e[kt]], end=E["e"][e[kt]], distance=E["d"][kt].astype(int), share=sh[kt].round(4), own_promoter=E["slf"][kt])))
        else: q.update(linked_genes=0, tested_genes=int(OK[i].sum()), linked_pct=0., genes_with_any_active_region=0)
        q.update(earlier_100kb=int((Z1[f"{src}|{v}"][i] & OK[i]).sum()), earlier_5Mb=int((Z0[f"{src}|{v}"][i] & OK[i]).sum())); out[v] = m; rows.append(q)
    return t, src, out, rows, LK
def jac(M): m = M[M.sum(1) >= 50].astype(float); i = m @ m.T; n = m.sum(1); j = i / (n[:, None] + n - i); return 100 * np.median(j[np.triu_indices(len(m), 1)]) if len(m) > 1 else np.nan
if __name__ == "__main__":
    setup(); MK = {m: marks(f) for m, f in FM.items()}
    with Pool(min(NC, 12)) as p: RS = p.map(one, [(t, "chip") for t in CT] + [(t, s) for s in ("own", "std") for t in TFS], chunksize=1)
    L_ = {f"{s}|{v}": np.zeros((len(TFS), nG), bool) for s in SN for v in VN}
    for t, s, o, _, _ in RS:
        for v, m in o.items(): L_[f"{s}|{v}"][TFS.index(t)] = m
    for v in VN: df = {t: int((L_[f"chip|{v}"][TFS.index(t)] != (Z1[f"chip|{v}"] & OK)[TFS.index(t)]).sum()) for t in CT}; print("check, ChIP-seq genes that differ from the earlier 100 kb lists", v, {t: n for t, n in df.items() if n} or "none")
    D = pd.DataFrame([r for x in RS for r in x[3]]); np.savez_compressed(f"{OB}/lists_peak_regions_100kb.npz", tfs=np.array(TFS), genes=np.array(UG), **L_); pd.concat([y for x in RS for y in x[4]]).to_csv(f"{OB}/links_peak_regions_100kb.tsv.gz", sep="\t", index=False); PO = []
    for n, ts, ss, v in (("19 ChIP TFs", CT, ("chip", "own", "std"), "ac"), ("77 TFs", TFS, ("own", "std"), "ac"), ("7 repressive TFs", REP, ("own", "std"), "ac"), ("7 repressive TFs", REP, ("own", "std"), "me3"), ("4 repressive TFs with ChIP-seq", [t for t in REP if t in CT], ("chip", "own", "std"), "ac"), ("4 repressive TFs with ChIP-seq", [t for t in REP if t in CT], ("chip", "own", "std"), "me3")):
        for s in ss: q = D[(D.binding == SN[s]) & (D.activity == VN[v]) & D.TF.isin(ts)]; z = q[q.linked_genes > 0]; md = lambda c: z[c].median(); PO.append(dict(TFs=n, binding=SN[s], activity=VN[v], TFs_with_a_list=len(z), median_regions=md("regions"), median_linked_genes=md("linked_genes"), smallest=z.linked_genes.min(), largest=z.linked_genes.max(), median_linked_pct=md("linked_pct"), TFs_over_half_of_genes=int((z.linked_pct > 50).sum()), TFs_under_50_genes=int((q.linked_genes < 50).sum()), TF_gene_pairs=int(z.linked_genes.sum()), links=int(z.links.sum()), median_genes_with_any_active_region=md("genes_with_any_active_region"), one_region_pct=md("linked_genes_with_one_region_pct"), own_promoter_pct=md("linked_through_own_promoter_pct"), median_distance=md("median_distance_of_nearest_link"), shared_by_two_TFs_pct=jac(L_[f"{s}|{v}"][[TFS.index(t) for t in ts]]), earlier_100kb_median=z.earlier_100kb.median(), earlier_5Mb_median=z.earlier_5Mb.median()))
    PO = pd.DataFrame(PO); print("@@POOLED"); print(PO.round(1).to_csv(sep="|", index=False)); print("@@PERTF"); print(D[["TF", "binding", "activity", "regions", "linked_genes", "linked_pct", "genes_with_any_active_region", "linked_genes_with_one_region_pct", "linked_through_own_promoter_pct", "earlier_100kb", "earlier_5Mb"]].round(1).to_csv(sep="|", index=False))
    note = pd.DataFrame(dict(note=["Regions: only the peaks of the TF (summit +/- 250 bp, merged). Activity: square root of binding x histone mark. Links within 100 kb, share of 0.02 or more of the activity x Hi-C contact of the TF's own regions.", "Raw binding data, no imputation. H3K27ac SRX18002015/16, H3K27me3 GSE293622, both HEK293T. H3K27me3 is meant for the repressive TFs.", "Genes: the 11,230 genes measured in the Perturb-seq, so the lists compare with the earlier ones. Nothing is scored against the knockdowns.", "genes_with_any_active_region: genes with a region with activity within 100 kb, without the 0.02 cutoff.", "linked_genes_with_one_region_pct: linked genes with a single active region within 100 kb; its share is 1 whatever its strength.", "earlier_100kb: also every promoter as a region in our data, 5 reads or more. earlier_5Mb: the same up to 5 Mb."]))
    with pd.ExcelWriter(f"{OB}/links_from_own_peaks_100kb.xlsx", engine="openpyxl") as w:
        for n, d in (("notes", note), ("pooled", PO), ("per_TF", D)): d.round(3).to_excel(w, sheet_name=n, index=False); ws = w.sheets[n]; ws.freeze_panes = "A2"; [setattr(ws.column_dimensions[y[0].column_letter], "width", 130 if n == "notes" else 24) for y in ws.columns]
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams["font.family"] = "Arial"; q = D[(D.activity == VN["ac"]) & D.TF.isin(CT)].pivot(index="TF", columns="binding", values="linked_genes").sort_values(SN["chip"], ascending=False); f, ax = plt.subplots(figsize=(12, 4.6)); x = np.arange(len(q))
    for j, (s, c) in enumerate((("chip", "#2E7D5B"), ("own", "#D98C1F"), ("std", "#EFCB98"))): ax.bar(x + (j - 1) * .27, q[SN[s]], .26, color=c, edgecolor="black", lw=.5, label={"chip": "ChIP-seq", "own": "Ours, q 0.05 peaks", "std": "Ours, standard peaks"}[s])
    ax.set_xticks(x, q.index, rotation=45, ha="right", rotation_mode="anchor", fontsize=11); ax.set_ylabel("Linked genes", fontsize=12); ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}")); ax.spines[["top", "right"]].set_visible(False); ax.legend(frameon=False, fontsize=11); ax.set_xlim(-.6, len(q) - .4); f.tight_layout(); f.savefig(f"{PI}/linked_genes_own_peaks_100kb_times_H3K27ac_chip_and_ours.png", dpi=300); print("done")
