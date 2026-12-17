# m87 (SPEC.md): one figure per picked example, in the style of the chr19 super-enhancer plot: edges above (red = matches the link), ABC links of the same TF below (blue = the link shown), log2 fold change of every tested gene after the knockdown; then reads, ChromHMM, genes, a close-up of the enhancer and the same gene in all 77 knockdowns.
import sys; sys.argv = ["x"]; sys.path[:0] = ["/work/users/d/y/dyy12/XuLab/regulatome/m80_gene_locus_multitf", "/work/users/d/y/dyy12/XuLab/paper_figures"]
from m80_common import *
from multiprocessing import Pool
from common import style
import matplotlib.pyplot as plt, matplotlib.ticker as mt
BD = f"{R}/m87_locus_examples"; O = f"{BD}/out"; PL = f"{BD}/plots"; os.makedirs(PL, exist_ok=True); FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment"; F3S = f"{X}/paper_figures/figure3/source_data"
S = pd.read_csv(f"{O}/selected.tsv", sep="\t").head(6); M = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Z, OK, T, G = M["Z"], M["OK"], list(M["tfs"].astype(str)), M["genes"].astype(str); LFC = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]
LK = pd.read_csv(f"{R}/m84_redo/out/own/links.tsv.gz", sep="\t"); LK = LK[LK.own_promoter == 0]; ED = pd.read_csv(f"{O}/edges_same_TF.tsv.gz", sep="\t"); GT, AL, _, _ = gtf()
H = pd.read_csv(f"{F3S}/hek293t_chromhmm18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"]); AT = pd.read_csv(f"{X}/data/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2], names=list("cse"))
GRP = {**{k: "enh" for k in ("EnhA1", "EnhA2", "EnhG1", "EnhG2", "EnhWk", "EnhBiv")}, **{k: "tss" for k in ("TssA", "TssFlnk", "TssFlnkU", "TssFlnkD", "TssBiv")}, "Tx": "tx", "TxWk": "tx", **{k: "rep" for k in ("ReprPC", "ReprPCWk", "Het", "ZNF/Rpts")}}; HC = dict(enh="#E67E22", tss="#C0392B", tx="#5D8AA8", rep="#7D8B99")
RED, BLUE, GREY, DARK, PALE, BAND, INK = "#B83A2E", "#24508F", "#B5B5B5", "#333333", "#C9C9C9", "#FCE9A8", "#1A1A1A"
W = []
for r in S.itertuples(): d = r.distance; p = max(60000, .3 * d); W.append((r.chrom, int(max(0, min(r.mid, r.TSS) - p)), int(max(r.mid, r.TSS) + p)))
def reads_(t):
    F = pd.read_csv(f"{FR}/TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 5], names=["c", "s", "e", "st"], dtype={"c": "category", "st": "category"}); p = np.where(F.st.values == "+", F.s.values, F.e.values - 1); c = F.c.astype(str).values; return t, len(F), [p[(c == a) & (p >= b) & (p < e)] for a, b, e in W]
with Pool(8) as p: RD = {t: (n, w) for t, n, w in p.map(reads_, TFS79, chunksize=1)}
def arc(ax, a, b, h, **k): q = np.linspace(0, 1, 120); ax.plot((a + (b - a) * q) / 1e6, h * np.sin(np.pi * q), **k)
def spread(x, gap, lo, hi):
    x = np.array(x, float)
    for _ in range(5000):
        d = np.diff(x); k = np.flatnonzero(d < gap - 1e-9)
        if not len(k): break
        for q in k: m = (gap - (x[q + 1] - x[q])) / 2; x[q] -= m; x[q + 1] += m
        x = np.clip(x, lo, hi)
    return x
for n_, r in enumerate(S.itertuples()):
    t, c, (_, a0, b0) = r.TF, r.chrom, W[n_]; i = T.index(t); style.use(base_pt=7, small_pt=6.5); w_in, hgt = 7.0, 5.35; fig = plt.figure(figsize=(w_in, hgt)); L, WD = .135, .85; xl = (a0 / 1e6, b0 / 1e6); span = b0 - a0; first = None
    def row(y, h):
        global first
        ax = fig.add_axes([L, y / hgt, WD, h / hgt], sharex=first); first = first or ax; ax.axvspan((r.mid - span * .004) / 1e6, (r.mid + span * .004) / 1e6, color=BAND, lw=0, zorder=0); ax.set_xlim(*xl); return ax
    lab = lambda y, s, **k: fig.text(L - .012, y / hgt, s, ha="right", va="center", **k); H_ = lambda d: .15 + .85 * min(1, d / (.75 * span))
    y = hgt - .1; fig.text(.01, y / hgt, f"{t}", fontsize=9, fontweight="bold", va="top"); fig.text(L, y / hgt, f"{t} enhancer peak linked to {r.gene}, {r.distance / 1e3:.0f} kb away", fontsize=8, va="top")
    # edges above, links below
    E = ED[(ED.TF == t) & (ED.c == c)]; m1, m2 = (E.s1 + E.e1) / 2, (E.s2 + E.e2) / 2; k = (np.minimum(m1, m2) >= a0) & (np.maximum(m1, m2) <= b0); E, m1, m2 = E[k], m1[k].values, m2[k].values
    hit = ((E.s1 < r.end) & (E.e1 > r.start) & (r.TSS < E.e2 + 5000) & (r.TSS + 1 > E.s2 - 5000)) | ((E.s2 < r.end) & (E.e2 > r.start) & (r.TSS < E.e1 + 5000) & (r.TSS + 1 > E.s1 - 5000)); hit = hit.values; CE = []
    if r.cicero_edge and not hit.any():
        q = edges(t); lo, hi = sorted((r.mid, r.TSS)); q = q[(q.c == c) & ((q.m1 - lo).abs() <= 5000) & ((q.m2 - hi).abs() <= 5000)]; CE = [(u, v) for u, v in zip(q.m1, q.m2)]
    y -= .22; ht = .62; y -= ht; ax = row(y, ht)
    for u, v, h in sorted(zip(m1, m2, hit), key=lambda q: q[2]): arc(ax, u, v, H_(abs(v - u)), color=RED if h else GREY, lw=1.6 if h else .6, zorder=4 if h else 2)
    for u, v in CE[:1]: arc(ax, u, v, H_(abs(v - u)), color=RED, lw=1.4, ls=(0, (3, 2)), zorder=4)
    ax.set_ylim(0, 1.05); ax.set_axis_off(); lab(y + ht / 2, "Coordinated\nbinding edges")
    if not len(E) and not CE: fig.text(L + WD / 2, (y + .2) / hgt, "none in this window", ha="center", color="#8C8C8C", fontsize=6.5)
    y -= ht; ax = row(y, ht); Q = LK[(LK.TF == t) & (LK.chrom == c) & (LK.start >= a0) & (LK.end <= b0) & (LK.TSS >= a0) & (LK.TSS <= b0)]; me = (Q.start == r.start) & (Q.gene == r.gene)
    for s_, e_, g_, h in sorted(zip(Q.start, Q.end, Q.TSS, me), key=lambda q: q[3]): u = (s_ + e_) / 2; arc(ax, u, g_, -H_(abs(g_ - u)), color=BLUE if h else GREY, lw=1.6 if h else .45, alpha=1 if h else .8, zorder=4 if h else 2)
    ax.axhline(0, color=INK, lw=.7, clip_on=False, zorder=5); ax.plot([r.TSS / 1e6], [0], "o", ms=4, color=BLUE, zorder=6, clip_on=False); ax.set_ylim(-1.05, 0); ax.set_axis_off(); ax.plot([r.TSS / 1e6] * 2, [-1.05, 0], color=BLUE, lw=.7, ls=(0, (1.5, 1.5))); lab(y + ht / 2, "ABC links")
    # fold changes
    y -= .58; ax = row(y, .5); B = [(int(p_), float(LFC[i, j]), abs(Z[i, j]) >= 2.5, G[j]) for j, p_ in zip(range(len(G)), TSSp[:len(G)]) if TSSc[j] == c and a0 <= p_ <= b0 and OK[i, j]]; lim = max(.35, 1.15 * max(abs(q[1]) for q in B)); bw = span * .0055
    for p_, v, h, g_ in sorted(B, key=lambda q: q[2]): ax.bar(p_ / 1e6, v, bw / 1e6, color=DARK if h else PALE, lw=0, zorder=3)
    v_ = dict((q[3], q) for q in B)[r.gene]; ax.bar(v_[0] / 1e6, v_[1], bw / 1e6, color=DARK, ec=BLUE, lw=1.1, zorder=5); ax.plot([r.TSS / 1e6] * 2, [-lim, lim], color=BLUE, lw=.7, ls=(0, (1.5, 1.5)), zorder=1); ax.axhline(0, color=INK, lw=.5); ax.set_ylim(-lim, lim); tk = .3 if lim < .75 else .5; ax.yaxis.set_major_locator(mt.FixedLocator([-tk, 0, tk])); ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{v:+.1f}".replace("-", "−") if v else "0")); ax.spines["bottom"].set_visible(False); ax.tick_params(bottom=False, labelbottom=False); fig.text(.01, (y + .25) / hgt, f"{t} knockdown\nlog2 fold change"if False else f"log2 FC,\n{t}\nknockdown", va="center", linespacing=1.05)
    N = sorted({(q[0], q[3]) for q in B if q[2] or q[3] == r.gene}); y -= .52; ax = row(y, .52); ax.set_axis_off(); ax.set_ylim(0, 1); X0 = np.array([q[0] for q in N]) / 1e6; gp = .125 / (WD * w_in) * span / 1e6; X1 = spread(X0, gp, xl[0] + gp / 2, xl[1] - gp / 2)
    for u, v, (_, g_) in zip(X0, X1, N): ax.plot([u, u, v, v], [1, .95, .86, .82], color="#8A8A8A", lw=.45, clip_on=False); ax.text(v, .79, g_, rotation=90, ha="center", va="top", fontstyle="italic", color=BLUE if g_ == r.gene else INK, fontweight="bold" if g_ == r.gene else "normal", fontsize=6.5)
    # reads: own, mean of the other TFs
    nb = 500; eb = np.linspace(a0, b0, nb + 1); rp = lambda t_, e: np.histogram(RD[t_][1][n_], e)[0] / RD[t_][0] * 1e6; own = rp(t, eb); oth = np.mean([rp(u, eb) for u in TFS79 if u != t], 0); top = max(own.max(), oth.max()) * 1.05; y -= .04
    for v, col, s_ in ((own, BLUE, f"{t} reads"), (oth, "#8C8C8C", "Other 78 TFs")):
        y -= .3; ax = row(y, .26); ax.fill_between((eb[:-1] + eb[1:]) / 2e6, 0, v, step="mid", color=col, lw=0); ax.set_ylim(0, top); ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_linewidth(.4); ax.tick_params(bottom=False, labelbottom=False); lab(y + .11, s_); ax.text(.998, .93, f"0–{top:.0f} per million", transform=ax.transAxes, ha="right", va="top", fontsize=5.5, color="#6E6E6E")
    y -= .17; ax = row(y, .11); ax.set_axis_off(); ax.set_ylim(0, 1); lab(y + .055, "ChromHMM")
    def hmm(ax, a, b):
        for q in H[(H.c == c) & (H.e > a) & (H.s < b)].itertuples():
            if q.st in GRP: ax.axvspan(max(q.s, a) / 1e6, min(q.e, b) / 1e6, color=HC[GRP[q.st]], lw=0)
    hmm(ax, a0, b0); y -= .42; ax = row(y, .38); ax.set_ylim(2, 0); ax.set_yticks([]); ax.spines["left"].set_visible(False); lab(y + .2, "Genes"); GS = sorted([(g_ != r.gene, -(q["e"] - q["s"]), g_, q) for g_, q in GT.items() if q["c"] == c and q["e"] > a0 and q["s"] < b0], key=lambda q: q[:3]); used = [[], []]
    for o_, _, g_, q in GS:
        u, v = max(q["s"], a0), min(q["e"], b0); nw = len(g_) * .058 / (WD * w_in) * span; m = min(max((u + v) / 2, a0 + nw / 2), b0 - nw / 2); lo, hi = min(u, m - nw / 2), max(v, m + nw / 2); k = next((k for k in (0, 1) if all(hi < x1 or lo > x2 for x1, x2 in used[k])), None); ln = 0 if k is None else k; col = BLUE if not o_ else "#6E6E6E"; ax.plot([u / 1e6, v / 1e6], [ln + .25] * 2, color=col, lw=.6, zorder=1 if k is None else 3, alpha=.5 if k is None else 1)
        for s_, e_ in q["exons"]:
            if e_ > a0 and s_ < b0: ax.add_patch(plt.Rectangle((s_ / 1e6, ln + .12), max(e_ - s_, span * .0007) / 1e6, .26, color=col, lw=0, zorder=2, alpha=.5 if k is None else 1))
        if k is not None: used[k].append((lo, hi)); ax.text(m / 1e6, ln + .43, g_, ha="center", va="top", fontsize=5.5, fontstyle="italic", color=col, fontweight="normal" if o_ else "bold")
    ax.xaxis.set_major_locator(mt.MaxNLocator(6)); ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%.2f")); ax.set_xlabel(f"Position on {c} (Mb, hg38)", labelpad=1)
    # close-up of the enhancer
    za, zb = r.mid - 5000, r.mid + 5000; ez = np.arange(za, zb + 1, 200); zo = rp(t, ez); zt = np.mean([rp(u, ez) for u in TFS79 if u != t], 0); yb, hb = .36, .62; ax = fig.add_axes([L, yb / hgt, .34, hb / hgt]); xc = (ez[:-1] + ez[1:]) / 2e6
    ax.axvspan(r.start / 1e6, r.end / 1e6, color=BAND, lw=0); ax.fill_between(xc, 0, zo, step="mid", color=BLUE, lw=0, alpha=.9); ax.step(xc, zt, where="mid", color="#8C8C8C", lw=.9); tp_ = max(zo.max(), zt.max()) * 1.1
    for q in AT[(AT.c == c) & (AT.e > za) & (AT.s < zb)].itertuples(): ax.add_patch(plt.Rectangle((max(q.s, za) / 1e6, -.17 * tp_), (min(q.e, zb) - max(q.s, za)) / 1e6, .08 * tp_, color=INK, lw=0, clip_on=False))
    for q in H[(H.c == c) & (H.e > za) & (H.s < zb)].itertuples():
        if q.st in GRP: ax.add_patch(plt.Rectangle((max(q.s, za) / 1e6, -.30 * tp_), (min(q.e, zb) - max(q.s, za)) / 1e6, .08 * tp_, color=HC[GRP[q.st]], lw=0, clip_on=False))
    ax.set_xlim(za / 1e6, zb / 1e6); ax.set_ylim(0, tp_); ax.spines["bottom"].set_visible(False); ax.set_xticks([]); ax.yaxis.set_major_locator(mt.MaxNLocator(3)); ax.set_ylabel("Reads per\nmillion", labelpad=2); ax.set_title(f"Enhancer, 10 kb ({r.own_reads} {t} reads in the peak)", loc="left", fontsize=7, pad=3); fig.text(L - .008, (yb - .13 * hb / 1.0) / hgt, "ATAC peak", ha="right", va="center", fontsize=5.5); fig.text(L - .008, (yb - .26 * hb) / hgt, "ChromHMM", ha="right", va="center", fontsize=5.5)
    # the gene in all knockdowns
    ax = fig.add_axes([.60, yb / hgt, .385, hb / hgt]); j = list(G).index(r.gene); o = [u for u in range(len(T)) if OK[u, j]]; o = sorted(o, key=lambda u: Z[u, j]); zz = np.array([Z[u, j] for u in o]); cl = [BLUE if u == i else DARK if abs(Z[u, j]) >= 2.5 else PALE for u in o]; ax.bar(range(len(o)), zz, .8, color=cl, lw=0); ax.axhline(0, color=INK, lw=.5)
    for v in (-2.5, 2.5): ax.axhline(v, color="#8C8C8C", lw=.5, ls=(0, (3, 2)))
    k = o.index(i); mx = max(3.2, np.abs(zz).max() * 1.18); rg = np.ptp([min(-3.2, zz.min()), max(3.2, zz.max())]); ax.set_ylim(min(-3.2, zz.min() - .22 * rg * (Z[i, j] < 0)), max(3.2, zz.max() + .22 * rg * (Z[i, j] > 0))); up = Z[i, j] > 0; ax.annotate(t, (k, Z[i, j]), xytext=(-4 if up else 4, 0), textcoords="offset points", ha="right" if up else "left", va="center", color=BLUE, fontweight="bold") if 0 else ax.text(k if not up else k + .6, Z[i, j] + (.02 if up else -.02) * np.ptp(ax.get_ylim()), t, ha="right" if up else "left", va="bottom" if up else "top", color=BLUE, fontweight="bold"); ax.spines["bottom"].set_visible(False); ax.set_xticks([]); ax.set_ylabel("z", labelpad=1); ax.set_title(f"{r.gene} in {len(o)} knockdowns", loc="left", fontsize=7, pad=3); ax.yaxis.set_major_locator(mt.MaxNLocator(4))
    # key
    kx = .01
    KEY = [(RED, "matching edge", "l"), (BLUE, "the link shown", "l"), (GREY, "other edges, links", "l"), (DARK, "|z| ≥ 2.5", "b"), (PALE, "|z| < 2.5", "b"), (HC["enh"], "enhancer", "b"), (HC["tss"], "promoter", "b"), (HC["tx"], "transcribed", "b"), (HC["rep"], "repressed", "b")]
    if CE: KEY[0] = (RED, "Cicero edge only", "d")
    elif not hit.any(): KEY = KEY[1:]
    for col, s_, kd in KEY:
        if kd in "ld": fig.add_artist(plt.Line2D([kx, kx + .02], [.06 / hgt] * 2, color=col, lw=1.6, ls="-" if kd == "l" else (0, (3, 2)))); dx = .025
        else: fig.add_artist(plt.Rectangle((kx, .025 / hgt), .011, .07 / hgt, transform=fig.transFigure, color=col, lw=0)); dx = .015
        fig.text(kx + dx, .06 / hgt, s_, va="center", fontsize=6); kx += dx + .0066 * len(s_) + .017
    nm = f"{n_ + 1}_{t}_{r.gene}"; [fig.savefig(f"{PL}/{nm}.{x}", dpi=400) for x in ("png", "pdf", "svg")]; plt.close(fig); print(nm, c, a0, b0, "edges", len(E), "matching", int(hit.sum()), "cicero", len(CE), "links", len(Q), "tested genes", len(B), "responders", [q[3] for q in B if q[2]], flush=True)
print("done")
