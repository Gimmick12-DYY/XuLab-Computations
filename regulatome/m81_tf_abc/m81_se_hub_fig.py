# m81 amendment 8 (SPEC.md): pictures of the super-enhancer example hub with the ABC links. Reads out/se_hub_fig/*.tsv (m81_se_hub_fig_data.py).
# Form 1: the Figure 3 browser (its own code, read from paper_figures/figure3/panels/se_browser.py and changed in memory; no Figure 3 file is written). Form 2: compact panel.
import sys; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D; from matplotlib.patches import Rectangle
R = Path("/work/users/d/y/dyy12/XuLab"); B = R / "regulatome/m81_tf_abc"; D = B / "out/se_hub_fig"; PL = B / "plots"; F3 = R / "paper_figures/figure3"
RG, ED, LK, GN, LP = [pd.read_csv(D / f"{x}.tsv", sep="\t", dtype={"id": str, "id1": str, "id2": str}, keep_default_na=False) for x in ("regions", "edges", "links", "genes", "loops")]
SE = (1248039, 1254347); L0, L1 = 430000, 1950000; RED, OR, GR, BL = "#C8553D", "#D98C1F", "#BDBDBD", "#3B6FB6"; CO = dict(EP=RED, SG=OR, N=GR); MID = {r.id: ((r.start + r.end) / 2 if r.id != "SE" else sum(SE) / 2) / 1e6 for r in RG.itertuples()}; PR = {r.id: r.promoter.split("/") for r in RG.itertuples()}
EPG = {(d, g) for e in ED[ED.cls == "EP"].itertuples() for p, d in ((e.id1, e.id2), (e.id2, e.id1)) for g in PR[p] if ((LK.id == d) & (LK.gene == g)).any()}; EG = {g for _, g in EPG}; SUP = set(GN.gene[GN.supported == 1]); IN = LK[LK.in_window == 1]; share = int(ED.shares_gene.sum()); cur = 3; assert (len(ED), share, (ED.cls == "EP").sum()) == (135, 61, 9); print("links behind the enhancer-to-promoter edges", sorted(EPG))
def edges(ax, z, up=1):
    for e in ED.assign(o=ED.cls.map(dict(N=0, SG=1, EP=2))).sort_values(["o", "on_loop"]).itertuples(): a, b = sorted((MID[e.id1], MID[e.id2])); q = np.linspace(a, b, 100); h = min(1, .12 + .88 * (b - a) / 1.1); ax.plot(q, h * np.sin(np.pi * (q - a) / (b - a)), color=CO[e.cls], lw=dict(N=.5, SG=1.0, EP=2.1)[e.cls] * z, alpha=dict(N=.75, SG=.9, EP=1)[e.cls], zorder=dict(N=2, SG=3, EP=4)[e.cls])
    ax.set_ylim(0, 1.08)
def links(ax, z):
    for l in IN.sort_values("share").itertuples():
        a, b = MID[l.id], l.TSS / 1e6; ep = (l.id, l.gene) in EPG; lo, hi = sorted((a, b))
        if hi - lo < 1e-4: continue
        q = np.linspace(lo, hi, 100); h = min(1, .1 + .9 * (hi - lo) / 1.1); ax.plot(q, -h * np.sin(np.pi * (q - lo) / (hi - lo)), color=BL, lw=(1.9 if ep else .35 + 1.6 * min(l.share, .5)) * z, alpha=1 if ep else .3, zorder=4 if ep else 2)
    ax.set_ylim(-1.08, 0)
def form1():
    s = (F3 / "panels/se_browser.py").read_text()
    def r(a, b):
        nonlocal s
        assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
    r("W0, H = 9.75, 4.87", "W0, H = 9.75, 5.75"); r("HERE = Path(__file__).resolve().parents[1]", f"HERE = Path({str(F3)!r})")
    i, j = s.index("    for r in HE.assign(o_="), s.index('    label(y3 + 0.26, "Cicero'); s = s[:i] + "    XEDGES(ax2, S * .72)\n" + s[j:]
    r("    # TF coverage tracks\n", '    y3 = y3 - 0.60\n    axl = fig.add_axes([Lx, y3 / H, AW, 0.56 / H], sharex=first)\n    stripes(axl)\n    XLINKS(axl, S * .72)\n    axl.set_axis_off()\n    label(y3 + 0.3, "ABC links\\nto genes", linespacing=0.95)\n\n    # TF coverage tracks\n')
    r('J["prio"] = [0 if g in prom else 2 for g in J.name2]', 'J["prio"] = [0 if g in XEG else 1 if g in XSUP else 2 for g in J.name2]'); r("c_ = (a_ + b_) / 2", "c_ = min((a_ + b_) / 2, XL[1] - w_ / 2 - 0.001)"); r('col = INK if r.prio == 0 else "#666666"', 'col = XRED if r.prio == 0 else INK if r.prio == 1 else "#A0A0A0"')
    # second key line: edges and links
    r("    # bottom key: ChromHMM colours and bands\n", '    kx = 0.008\n    for c_, l_, wd_ in XKEY:\n        fig.add_artist(plt.Line2D([kx, kx + 0.022 * W0 / W], [-0.1 / H] * 2, transform=fig.transFigure, color=c_, lw=1.6 * S))\n        fig.text(kx + 0.028 * W0 / W, -0.1 / H, l_, va="center", fontsize=F_SMALL)\n        kx += wd_ * W0 / W\n    # bottom key: ChromHMM colours and bands\n'); r('"se_browser", bbox_inches', '"se_hub_chr19_fig3_browser_with_abc", bbox_inches')
    g = dict(__name__="fig3_browser_copy", __file__=str(F3 / "panels/se_browser.py"), XEDGES=edges, XLINKS=links, XEG=EG, XSUP=SUP, XRED=RED, XKEY=[(RED, "Enhancer-to-promoter edge, ABC supported", .29), (OR, "Edge sharing an ABC gene", .19), (GR, "Edge not supported", .15), (BL, "ABC link", .1)]); exec(compile(s, "se_browser_with_abc", "exec"), g); g["main"](F3 / "source_data", PL)
def form2(mode, w, h, fs, z):
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42}); f = plt.figure(figsize=(w, h)); X0, XW = .105, .70; pos = dict(e=(.665, .275), r=(.625, .035), l=(.535, .085), g=(.335, .195), a=(.115, .215)); ax = {}
    for k, (y, hh) in pos.items():
        a = ax[k] = f.add_axes([X0, y, XW, hh]); a.set_xlim(L0 / 1e6, L1 / 1e6); a.set_yticks([]); [s.set_visible(False) for s in a.spines.values()]; a.tick_params(bottom=False, labelbottom=False); a.set_facecolor("none"); a.axvspan((SE[0] - 2500) / 1e6, (SE[1] + 2500) / 1e6, color="#FFE9A8", lw=0, zorder=0)
    edges(ax["e"], z); links(ax["a"], z)
    for r in RG.itertuples(): a, b = (SE if r.id == "SE" else (r.start, r.end)); m, wd = (a + b) / 2e6, max((b - a) / 1e6, .0055); ax["r"].add_patch(Rectangle((m - wd / 2, .1), wd, .8, color="#B38F00" if r.id == "SE" else "#444444", lw=0, zorder=3))
    for a, b in LP.itertuples(index=False): q = np.linspace(a + 5000, b + 5000, 60) / 1e6; ax["l"].plot(q, -min(1, (b - a) / 9e5) * np.sin(np.pi * (q - q[0]) / (q[-1] - q[0])), color="#555555", lw=.6 * z, alpha=.6)
    ax["l"].set_ylim(-1.08, 0); G = ax["g"]; NR = 4; G.set_ylim(NR, 0); rn = f.canvas.get_renderer(); G.figure.canvas.draw(); taken = [[] for _ in range(NR)]; J = GN.assign(p=[0 if g in EG else 1 if g in SUP else 2 for g in GN.gene]); lab = 0; miss = []
    best = IN.groupby("gene").share.max()
    for r in J.assign(s=J.gene.map(best).fillna(0)).sort_values(["p", "s"], ascending=[True, False], kind="stable").itertuples():
        a, b = max(r.start, L0) / 1e6, min(r.end, L1) / 1e6; c = RED if r.p == 0 else "#222222" if r.p == 1 else "#B5B5B5"; t = G.text((a + b) / 2, 0, r.gene, fontsize=fs * (.78 if r.p else .9), fontstyle="italic", fontweight="bold" if r.p == 0 else "normal", color=c, ha="center", va="center"); bb = t.get_window_extent(rn).transformed(G.transData.inverted()); tw = bb.x1 - bb.x0; cx = np.clip((a + b) / 2, L0 / 1e6 + tw / 2, L1 / 1e6 - tw / 2); u, v = min(a, cx - tw / 2), max(b, cx + tw / 2)
        k = next((k for k in range(NR) if all(v + .004 < x or u - .004 > y for x, y in taken[k])), None) if r.p < 2 else None
        if k is None: t.remove(); k = next((k for k in range(NR) if all(b + .001 < x or a - .001 > y for x, y in taken[k])), NR - 1); taken[k].append((a, b)); miss += [r.gene] if r.p < 2 else []
        else: t.set_position((cx, k + .68)); taken[k].append((u, v)); lab += 1
        G.add_patch(Rectangle((a, k + .15), max(b - a, .002), .17, color=c, lw=0, zorder=3)); x = (r.start if r.strand == "+" else r.end) / 1e6
        if L0 / 1e6 <= x <= L1 / 1e6: G.annotate("", xy=(x + (.008 if r.strand == "+" else -.008), k + .07), xytext=(x, k + .07), arrowprops=dict(arrowstyle="-|>", color=c, lw=.7 * z, mutation_scale=5 * z, shrinkA=0, shrinkB=0))
    print(mode, "gene names drawn", lab, "linked genes without a name", miss)
    for k, t in dict(e="Hub edges", r="Hub regions", l="Hi-C loops", g="Genes", a="ABC links\nto genes").items(): y, hh = pos[k]; f.text(X0 - .008, y + hh / 2, t, ha="right", va="center", fontsize=fs)
    a = ax["a"]; a.spines["bottom"].set_visible(True); a.spines["bottom"].set_linewidth(.8 * z); a.tick_params(bottom=True, labelbottom=True, labelsize=fs, width=.8 * z, length=4 * z); a.set_xticks(np.arange(.6, 1.95, .2)); a.set_xlabel("chr19 position (Mb, hg38)", fontsize=fs, labelpad=2 * z); f.text(X0 + XW * (sum(SE) / 2 - L0) / (L1 - L0), .948, "super-enhancer", ha="center", va="bottom", fontsize=fs, color="#8A6A00", fontweight="bold")
    f.legend(handles=[Line2D([], [], color=c, lw=2.2 * z, label=l) for c, l in ((RED, "Enhancer to promoter"), (OR, "Share a linked gene"), (GR, "Not supported"), (BL, "ABC link"))], frameon=False, fontsize=fs * .9, loc="upper left", bbox_to_anchor=(.815, .97), handlelength=1.3, borderaxespad=0, labelspacing=.35)
    b = f.add_axes([.882, .24, .112, .40]); v = [100 * share / 135, 100 * cur / 135, 34.1]; b.bar(range(3), v, .68, color=[OR, "#9A9A9A", "#D9D9D9"]); [b.text(i, y + 1, f"{y:.0f}%", ha="center", va="bottom", fontsize=fs) for i, y in enumerate(v)]; b.set_xticks(range(3), ["New ABC", "Current ABC", "Read-matched\npairs"], rotation=50, ha="right", rotation_mode="anchor", fontsize=fs * .9); b.set_yticks([0, 20, 40]); b.set_ylim(0, 53); b.tick_params(labelsize=fs * .9, width=.8 * z, length=3.5 * z); b.set_ylabel("Share a linked gene (%)", fontsize=fs * .95, labelpad=6 * z); [b.spines[s].set_visible(False) for s in ("top", "right")]; [b.spines[s].set_linewidth(.8 * z) for s in ("left", "bottom")]
    [f.savefig(PL / f"se_hub_chr19_abc_support_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
form2("slide", 13.0, 6.6, 13, 1.0); form2("paper", 7.2, 3.66, 6.6, .55); form1(); print("done")
