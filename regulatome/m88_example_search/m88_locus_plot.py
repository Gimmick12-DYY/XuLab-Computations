# m88: browser plot of each picked example in the design of the chr19 hub plot (m84_hub_per_tf.py): per TF its coordinated binding edges (above),
# its current ABC links (below), fold change of every tested gene after its knockdown, then ChromHMM, gene starts and genes.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf"); sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/paper_figures")
from m80_common import *
from common import style
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker as mt
style.use(7.0, 7.0); O = f"{R}/m88_example_search/out"; PL = f"{O}/locus_plots"; os.makedirs(PL, exist_ok=True); F3S = f"{X}/paper_figures/figure3/source_data"
PICK = [("ZBTB7A", "PLPPR3"), ("CTCF", "UBL3"), ("MAZ+E4F1", "TMEM14A"), ("E4F1", "GTPBP3"), ("ZNF507", "GNPTG"), ("E4F1", "MYDGF"), ("NME2", "ZNF608"), ("CTCF", "UBQLN4")]
C = pd.read_csv(f"{O}/examples_checked.tsv", sep="\t"); LK = pd.read_csv(f"{O}/links_100kb.tsv.gz", sep="\t"); LK = LK[LK.source == "own"]; ED = pd.read_csv(f"{R}/m87_locus_examples/out/edges_same_TF.tsv.gz", sep="\t")
M = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z, OK, T, G = M["Z"], M["OK"], list(M["tfs"].astype(str)), M["genes"].astype(str); LFC = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]; gi = {g: k for k, g in enumerate(G)}
RS = pd.read_csv(f"{F3S}/refseq_select_tss.tsv.gz", sep="\t").drop_duplicates("gene"); HM = pd.read_csv(f"{F3S}/hek293t_chromhmm18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"]); SE = pd.read_csv(f"{X}/results_3d_model/se_sedb/HEK293T_WT_SEdb_SE_02_1951_hg38.bed", sep="\t", header=None, usecols=[0, 1, 2], names=["c", "s", "e"]); GT, AL, _, _ = gtf()
GROUP = {"EnhA1": "enhancer", "EnhA2": "enhancer", "EnhG1": "enhancer", "EnhG2": "enhancer", "EnhWk": "enhancer", "EnhBiv": "enhancer", "TssA": "TSS/flank", "TssFlnk": "TSS/flank", "TssFlnkU": "TSS/flank", "TssFlnkD": "TSS/flank", "TssBiv": "TSS/flank", "Tx": "transcribed", "TxWk": "transcribed", "ReprPC": "repressed", "ReprPCWk": "repressed", "Het": "repressed", "ZNF/Rpts": "repressed"}
GCOL = {"enhancer": "#E67E22", "TSS/flank": "#C0392B", "transcribed": "#5D8AA8", "repressed": "#7D8B99"}; BAND_SE, TXT_SE, BAND_EN, INK = "#FFE9A8", "#8A6A00", "#FCDCC2", "#222222"
TFC = dict(ZNF507="#C48311", NME2="#739B64", E4F1="#712F55", CTCF="#1F7A8C", ZBTB7A="#B0307A", MAZ="#4A4E9E"); RED, GREY, BLUE, UP, DN, UPp, DNp = "#C8553D", "#BDBDBD", "#24508F", "#C8553D", "#3B6FB6", "#EBC2B8", "#BBCDE6"
HE_, HL, HB, GAP, HT_, LX, AW = .50, .50, .50, .20, .66, 1.0, 6.2; W5 = 5000
hgt = lambda d, span: min(1, .15 + .85 * d / span)
def draw(tfs, gene):
    rr = [C[(C.TF == t) & (C.gene == gene)].iloc[0] for t in tfs]; c = rr[0].chrom; site = int(np.mean([r.mid for r in rr])); g0 = int(rr[0].refseq_start); lo_, hi_ = min(site, g0), max(site, g0); pad = max(60000, .6 * (hi_ - lo_)); W0, W1 = int(lo_ - pad), int(hi_ + pad); span = W1 - W0
    tss = RS[(RS.chrom == c) & (RS.tss > W0) & (RS.tss < W1)]; se = SE[(SE.c == c) & (SE.e > site - 2000) & (SE.s < site + 2000)]; band = (se.s.min(), se.e.max()) if len(se) else (min(r.start for r in rr) - 1500, max(r.end for r in rr) + 1500)
    eb = (min(r.start for r in rr) - 500, max(r.end for r in rr) + 500); D = {}
    for t, r in zip(tfs, rr):
        i = T.index(t); e = ED[(ED.TF == t) & (ED.c == c)]; cx = edges(t); e = pd.concat([pd.DataFrame({"a": (e.s1 + e.e1) // 2, "b": (e.s2 + e.e2) // 2}), pd.DataFrame({"a": cx.m1, "b": cx.m2}) if cx is not None and len(cx) else None]); e = pd.DataFrame({"a": e.min(1).values, "b": e.max(1).values}).drop_duplicates(); e = e[(e[["a", "b"]].min(1) >= W0) & (e[["a", "b"]].max(1) <= W1)]
        l = LK[(LK.TF == t) & (LK.chrom == c)]; l = l[((l.start + l.end) // 2 >= W0) & ((l.start + l.end) // 2 <= W1) & (l.TSS >= W0) & (l.TSS <= W1)]; rt = dict(zip(RS.gene, RS.tss)); l = pd.DataFrame({"m": (l.start + l.end) // 2, "g": [rt.get(g, x) if abs(rt.get(g, x) - x) <= 5000 else x for g, x in zip(l.gene, l.TSS)], "gene": l.gene}).drop_duplicates()
        mt_ = lambda a, b, m, g: (abs(np.minimum(m, g) - a) <= W5) & (abs(np.maximum(m, g) - b) <= W5); l["k"] = [(gn == gene and abs(m - r.mid) < 600) or bool(mt_(e.a, e.b, m, g).any()) for m, g, gn in zip(l.m, l.g, l.gene)]
        if not l.k.any(): l.loc[len(l)] = [r.mid, r.refseq_start, gene, True]
        e["red"] = [bool(mt_(a, b, l.m.values, l.g.values)[l.k.values].any()) for a, b in zip(e.a, e.b)]
        B = [(x, float(LFC[i, gi[g]]), abs(float(Z[i, gi[g]])) >= 2.5, g) for g, x in zip(tss.gene, tss.tss) if g in gi and OK[i, gi[g]]]; D[t] = (e, l, B, {gn: g for gn, g in zip(l.gene[l.k], l.g[l.k])})
    LIM = max(.35, max(abs(v) for t in tfs for _, v, _, _ in D[t][2]) * 1.08); HIT = {g for t in tfs for _, _, h, g in D[t][2] if h}
    names = {t: sorted({g: (x, g, h, v) for x, v, h, g in D[t][2] if h or g in D[t][3]}.values()) for t in tfs}
    H = .35 + sum(HE_ + HL + HB + GAP + HT_ for t in tfs) + .12 + .2 + 1.15 + .3; WD = LX + AW + .25; fig = plt.figure(figsize=(WD, H)); y = H - .35; XL = (W0 / 1e6, W1 / 1e6); first = None; mb_in = span / 1e6 / AW
    def bands(a):
        a.axvspan(band[0] / 1e6, band[1] / 1e6, color=BAND_SE if len(se) else BAND_EN, lw=0, zorder=.5)
        for x in band: a.axvline(x / 1e6, color="#B38F00" if len(se) else "#E67E22", lw=.5, zorder=.6)
        if len(se): a.axvspan(eb[0] / 1e6, eb[1] / 1e6, color=BAND_EN, lw=0, zorder=.55); [a.axvline(x / 1e6, color="#E67E22", lw=.5, zorder=.6) for x in eb]
    fig.text(LX / WD, (H - .06) / H, f"{c}:{W0 + 1:,}–{W1:,} (hg38)", ha="left", va="top", fontsize=8, fontweight="bold")
    def ax_(y0, h):
        nonlocal first; a = fig.add_axes([LX / WD, y0 / H, AW / WD, h / H], sharex=first); first = first or a; return a
    for t in tfs:
        e, l, B, RG = D[t]; col = TFC.get(t, "#444444")
        a = ax_(y - HE_, HE_); bands(a); a.axhline(0, color="#9A9A9A", lw=.4)
        for q in e.sort_values("red").itertuples(): u = np.linspace(q.a, q.b, 120) / 1e6; a.plot(u, hgt(q.b - q.a, span) * np.sin(np.pi * (u - u[0]) / (u[-1] - u[0])), color=RED if q.red else GREY, lw=1.9 if q.red else 1.1, zorder=4 if q.red else 3)
        a.set_ylim(0, 1.08); a.set_axis_off(); fig.text((LX - .06) / WD, (y - HE_) / H, t, ha="right", va="center", fontstyle="italic", fontweight="bold", color=col, fontsize=8); y -= HE_
        a = ax_(y - HL, HL); bands(a)
        for q in l.sort_values("k").itertuples(): u = np.linspace(0, 1, 120); a.plot((q.m + (q.g - q.m) * u) / 1e6, -hgt(abs(q.g - q.m), span) * np.sin(np.pi * u), color=BLUE if q.k else "#A6A6A6", lw=1.9 if q.k else .5, alpha=1 if q.k else .75, zorder=4 if q.k else 2)
        for x in sorted(set(RG.values())): a.plot([x / 1e6] * 2, [-1.08, 0], color=BLUE, lw=.6, ls=(0, (2, 2)), zorder=3)
        a.axhline(0, color=INK, lw=.8, zorder=5, clip_on=False); a.patch.set_visible(False); a.set_ylim(-1.08, 0); a.set_axis_off(); y -= HL
        a = ax_(y - HB, HB); bands(a); a.axhline(0, color=INK, lw=.5, zorder=5); bw = span / 1e6 * .0056
        for x in sorted(set(RG.values())): a.plot([x / 1e6] * 2, [-LIM, LIM], color=BLUE, lw=.6, ls=(0, (2, 2)), zorder=1)
        for x, v, h, g in sorted(B, key=lambda r: r[2]): a.bar(x / 1e6, v, bw, color=(UP if v > 0 else DN) if h else (UPp if v > 0 else DNp), lw=0, zorder=4)
        tk = .5 if LIM > .55 else .25; a.set_ylim(-LIM, LIM); a.spines["bottom"].set_visible(False); a.tick_params(bottom=False, labelbottom=False); a.yaxis.set_major_locator(mt.FixedLocator([-tk, 0, tk])); a.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{2 ** v:.2f}".rstrip("0").rstrip("."))); a.tick_params(axis="y", labelsize=7, length=2, pad=1.5); a.spines["left"].set_bounds(-tk, tk); fig.text((LX - .32) / WD, (y - HB / 2) / H, "Fold\nchange", ha="right", va="center", fontsize=7, linespacing=.95); y -= HB
        a = ax_(y - HT_, HT_); a.set_axis_off(); a.set_ylim(0, 1); NM = names[t]; X0 = np.array([n[0] for n in NM]) / 1e6; sp_ = .118 * mb_in; Xs = X0.copy()
        for _ in range(4000):
            d = np.diff(Xs); k = np.flatnonzero(d < sp_ - 1e-9)
            if not len(k): break
            for q in k: m = (sp_ - (Xs[q + 1] - Xs[q])) / 2; Xs[q] -= m; Xs[q + 1] += m
            Xs = np.clip(Xs, XL[0] + sp_ / 2, XL[1] - sp_ / 2)
        for (x, g, h, v), p, q in zip(NM, X0, Xs): a.plot([p, p, q, q], [1, .94, .84, .80], color="#8A8A8A", lw=.45, clip_on=False); a.text(q, .78, g, rotation=90, ha="center", va="top", fontsize=7, fontstyle="italic", fontweight="bold" if h else "normal", color=(UP if v > 0 else DN) if h else INK)
        y -= HT_ + GAP
    y += GAP - .12; a = ax_(y - .15, .15); bands(a); a.set_ylim(0, 1); a.set_axis_off()
    for q in HM[(HM.c == c) & (HM.e > W0) & (HM.s < W1)].itertuples():
        if GROUP.get(q.st): a.add_patch(plt.Rectangle((q.s / 1e6, .08), (q.e - q.s) / 1e6, .84, color=GCOL[GROUP[q.st]], lw=0, zorder=2))
    a.text(-.006, .5, "ChromHMM", transform=a.transAxes, ha="right", va="center", fontsize=7); y -= .2
    a = ax_(y - .14, .14); bands(a); a.set_ylim(0, 1); a.set_axis_off(); a.axhline(0, color=INK, lw=.8); TG = {g for t in tfs for _, _, _, g in D[t][2]}
    for x, g in zip(tss.tss, tss.gene):
        if g in TG: a.plot([x / 1e6] * 2, [0, .9], color=INK if g in HIT or g == gene else "#7A7A7A", lw=1.3 if g in HIT or g == gene else .8, zorder=3)
    a.text(-.006, .4, "Gene starts", transform=a.transAxes, ha="right", va="center", fontsize=7); y -= .2
    NR = 4; a = ax_(y - 1.15, 1.15); bands(a); a.set_ylim(NR, 0); a.set_yticks([]); [a.spines[s].set_visible(False) for s in ("left", "right", "top")]; a.set_xlabel(f"{c} position (Mb, hg38)", fontsize=8, labelpad=1); a.tick_params(labelsize=8); a.text(-.006, .5, "Genes", transform=a.transAxes, ha="right", va="center", fontsize=7)
    rnd = fig.canvas.get_renderer(); tw = lambda s, **k: (lambda x: (x.get_window_extent(rnd).width / fig.dpi * mb_in, x.remove())[0])(fig.text(0, 0, s, **k)); bold = HIT | {gene} | {g for t in tfs for g in D[t][3]}
    J = sorted([(0 if g in bold else 2, -(q["e"] - q["s"]), g, q) for g, q in GT.items() if q["c"] == c and not g.startswith("ENSG") and q["e"] > W0 and q["s"] < W1], key=lambda r: r[:2]); rows = {k: [] for k in range(NR)}
    if len(se): sc = (band[0] + band[1]) / 2e6; w_ = tw("super-enhancer", fontsize=7, fontweight="bold"); rows[0].append((sc - w_ / 2 - .002 * mb_in, sc + w_ / 2)); a.text(sc, .62, "super-enhancer", ha="center", va="center", color=TXT_SE, fontweight="bold", fontsize=7, zorder=5, bbox=dict(fc="white", ec="none", pad=.2, alpha=.7))
    else: sc = (band[0] + band[1]) / 2e6; w_ = tw("enhancer", fontsize=7, fontweight="bold"); rows[0].append((sc - w_ / 2, sc + w_ / 2)); a.text(sc, .62, "enhancer", ha="center", va="center", color="#B35A00", fontweight="bold", fontsize=7, zorder=5, bbox=dict(fc="white", ec="none", pad=.2, alpha=.7))
    free = lambda k, p, q: all(q + .004 * mb_in < u or p - .004 * mb_in > v for u, v in rows[k])
    def model(q, k, cl):
        y_ = k + .17; p, r_ = max(q["s"], W0) / 1e6, min(q["e"], W1) / 1e6; a.plot([p, r_], [y_, y_], color=cl, lw=.7, zorder=3, solid_capstyle="butt")
        for es, ee in q["exons"]:
            if ee > W0 and es < W1: a.add_patch(plt.Rectangle((es / 1e6, y_ - .13), max((ee - es) / 1e6, span / 1e6 * .0007), .26, color=cl, lw=0, zorder=4))
        s0 = (q["s"] if q["strand"] == "+" else q["e"]) / 1e6; d_ = (.006 if q["strand"] == "+" else -.006) * span / 1e6
        if XL[0] <= s0 <= XL[1]: a.plot([s0, s0], [y_, y_ - .2], color=cl, lw=.7, zorder=4); a.annotate("", xy=(s0 + d_, y_ - .2), xytext=(s0, y_ - .2), arrowprops=dict(arrowstyle="-|>", color=cl, lw=.7, mutation_scale=5, shrinkA=0, shrinkB=0), zorder=4)
    for pr, _, g, q in J:
        cl = INK if pr == 0 else "#666666"; p, r_ = max(q["s"], W0) / 1e6, min(q["e"], W1) / 1e6; kw = dict(fontstyle="italic", fontweight="bold", fontsize=7) if pr == 0 else dict(fontstyle="italic", fontsize=6.5); w_ = tw(g, **kw); cc = min(max((p + r_) / 2, XL[0] + w_ / 2), XL[1] - w_ / 2)
        ok = next((k for k in range(NR) if free(k, min(p, cc - w_ / 2), max(r_, cc + w_ / 2))), None)
        if ok is not None: rows[ok].append((min(p, cc - w_ / 2), max(r_, cc + w_ / 2))); model(q, ok, cl); a.text(cc, ok + .62, g, ha="center", va="center", color=cl, zorder=5, **kw)
    first.set_xlim(*XL); [x.set_xlim(*XL) for x in fig.axes]
    K1 = [(GCOL["enhancer"], "Enhancer", 0), (GCOL["TSS/flank"], "TSS/flank", 0), (GCOL["transcribed"], "Transcribed", 0), (GCOL["repressed"], "Repressed", 0), (BAND_EN, "Example enhancer", 0)] + ([(BAND_SE, "Super-enhancer (SEdb)", 0)] if len(se) else [])
    K2 = [(RED, "Coordinated binding edge with a matching ABC link", 1), (BLUE, "Matching ABC link", 1), (GREY, "Other edges (above) and ABC links (below)", 1)]; K3 = [(UP, "Up, |z| ≥ 2.5", 0), (DN, "Down, |z| ≥ 2.5", 0), (UPp, "Up, |z| < 2.5", 0), (DNp, "Down, |z| < 2.5", 0)]
    for yy, K in ((-.12, K1), (-.34, K2), (-.56, K3)):
        kx = .1
        for cl, lab, ln in K:
            fig.add_artist(plt.Line2D([kx / WD, (kx + .2) / WD], [yy / H] * 2, transform=fig.transFigure, color=cl, lw=1.8) if ln else plt.Rectangle((kx / WD, (yy - .045) / H), .12 / WD, .09 / H, transform=fig.transFigure, color=cl, lw=0)); t_ = fig.text((kx + (.26 if ln else .17)) / WD, yy / H, lab, va="center", fontsize=7); kx += (.26 if ln else .17) + t_.get_window_extent(rnd).width / fig.dpi + .25
    n = f"{'_'.join(tfs)}_{gene}"
    for x in ("png", "pdf", "svg"): fig.savefig(f"{PL}/{n}.{x}", dpi=300 if x == "png" else None, bbox_inches="tight", pad_inches=.03)
    plt.close(fig); print(n, "window", W0, W1, "edges", {t: (len(D[t][0]), int(D[t][0].red.sum())) for t in tfs}, "links", {t: (len(D[t][1]), int(D[t][1].k.sum())) for t in tfs}, "hits", sorted(HIT), flush=True)
for t, g in PICK: draw(t.split("+"), g)
print("done")
