# m80 (SPEC.md): one multi-TF locus browser per picked gene -> plots/<gene>.{pdf,svg,png}
import json, sys
from collections import Counter
import numpy as np, pandas as pd
X = "/work/users/d/y/dyy12/XuLab"; sys.path.insert(0, f"{X}/paper_figures")
from common import style
style.use(base_pt=6.5, small_pt=5.5)
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse, Rectangle
B = f"{X}/regulatome/m80_gene_locus_multitf"; O = f"{B}/out"
PK = json.load(open(f"{O}/picks.json")); TR = np.load(f"{O}/tracks.npz"); CH = pd.read_csv(f"{O}/chromhmm.tsv", sep="\t"); MH = pd.read_csv(f"{O}/motif_hits.tsv", sep="\t")
COL = ["#D55E00", "#0072B2", "#009E73", "#CC79A7", "#E0A100", "#56B4E9", "#6A3D9A", "#8C510A", "#6BA32D", "#B2182B", "#1B4F5C", "#9A8F00", "#8C8CD9", "#E78AC3"]
CO = {}; freq = Counter(t for k in PK for t in k["shown"])
for t in sorted(freq, key=lambda t: (-freq[t], t)):  # same colour for a TF in every figure, distinct inside each figure
    used = {CO[u] for k in PK if t in k["shown"] for u in k["shown"] if u in CO}; CO[t] = next(c for c in COL if c not in used)
HMM = {"TssA": "promoter", "TssFlnk": "tss_flank", "TssFlnkU": "tss_flank", "TssFlnkD": "tss_flank", "TssBiv": "tss_flank", "EnhA1": "active_enh", "EnhA2": "active_enh", "EnhG1": "active_enh", "EnhG2": "active_enh", "EnhWk": "weak_enh", "EnhBiv": "weak_enh", "Tx": "transcribed", "TxWk": "transcribed", "ReprPC": "repressed", "ReprPCWk": "repressed", "Het": "repressed", "ZNF/Rpts": "repressed", "Quies": "quiescent"}
HL = [("promoter", "Active TSS"), ("tss_flank", "TSS flank / bivalent"), ("active_enh", "Active enhancer"), ("weak_enh", "Weak / bivalent enhancer"), ("transcribed", "Transcribed"), ("repressed", "Repressed"), ("quiescent", "Quiescent")]
N, HM = style.NEUTRAL, style.CHROMHMM
UP, DN = "#B83A2E", "#2F6DA8"
def pile(key, gene, a, b, n, ext=75):
    """Mean number of reads (each 5-prime end widened to +-75 bp) over n equal bins, per million reads."""
    p = TR[f"{key}|{gene}"]; d = np.zeros(b - a + 1); s = np.clip(p - ext - a, 0, b - a); e = np.clip(p + ext - a, 0, b - a); np.add.at(d, s, 1); np.add.at(d, e, -1); v = np.cumsum(d)[:-1] * 1e6 / TR[f"{key}|total"][0]
    ed = np.linspace(0, b - a, n + 1).astype(int); return a + (ed[:-1] + ed[1:]) / 2, np.add.reduceat(v, ed[:-1]) / np.diff(ed)
W = 183; LX, MW = 27, 90; KX, KW = LX + MW + 3, 13; ZX = KX + KW + 5; ZW = W - ZX - 2
RH, ATH, CHH, S1H, CBH, PLH = 5.0, 6.0, 2.4, 16, 12, 3.1
def fig_(k):
    g, a, b, show = k["gene"], k["a"], k["b"], k["shown"]; za, zb = k["zoom"]["s"], k["zoom"]["e"]; nT = len(show)
    # gene rows: greedy packing with room for the name
    mm = (b - a) / MW; lanes = []; GL = []
    for q in sorted([q for q in k["genes"] if not q["name"].startswith("ENSG") and (min(q["e"], b) - max(q["s"], a) >= 1000 or q["s"] >= a and q["e"] <= b)], key=lambda q: (q["name"] != g, q["s"])):
        s, e = max(q["s"], a), min(q["e"], b); w = max(e - s, (len(q["name"]) * 1.25 + 1) * mm); s0 = (s + e) / 2 - w / 2; s0 = min(max(s0, a), b - w); sp = (min(s, s0) - mm, max(e, s0 + w) + mm)
        i = next((i for i, l in enumerate(lanes) if all(sp[1] <= x or sp[0] >= y for x, y in l)), None)
        if i is None: lanes.append([]); i = len(lanes) - 1
        lanes[i].append(sp); GL.append((q, i, s, e, s0 + w / 2))
    GH = 5.6 * len(lanes)
    PR = k["pairs"]; PRH = 1.2 + PLH * max(len(PR), 2)
    TOP, SEP = 10, 1.6; H = TOP + GH + SEP + nT * RH + SEP + ATH + CHH + SEP * 2 + S1H + SEP + CBH + SEP + PRH + 3
    f = style.figure_mm(W, H); y = H - TOP
    def ax(x0, y0, w, h, lim=None):
        z = f.add_axes([x0 / W, y0 / H, w / W, h / H]); z.set_axis_off()
        if lim: z.set_xlim(*lim)
        return z
    def txt(x0, y0, s, **kw): kw.setdefault("va", "center"); return f.text(x0 / W, y0 / H, s, **kw)
    # header
    txt(LX, H - 2.6, g, fontsize=9, fontweight="bold", fontstyle="italic", ha="left"); txt(LX + MW, H - 2.6, f"{k['chrom']}:{a:,}–{b:,} (hg38)", ha="right", fontsize=6)
    sb = max(s for s in (5000, 10000, 20000, 50000) if s <= (b - a) / 3.5); h = ax(LX, H - 8, MW, 3, (a, b)); h.set_ylim(0, 1); h.plot([a, a + sb], [.35, .35], color=N.ink, lw=1.1, solid_capstyle="butt"); h.text(a + sb + mm, .35, f"{sb // 1000} kb", va="center", fontsize=5.5)
    txt(KX + KW / 2, H - 4.6, "Perturb-seq z\n(all cells)", ha="center", fontsize=5.5, linespacing=1.05); txt(ZX, H - 2.6, "Most-bound linked element", ha="left", fontsize=6.5, fontweight="bold"); txt(ZX, H - 5.6, f"{k['chrom']}:{za:,}–{zb:,}", ha="left", fontsize=5.5)
    z_top = y; body_bot = y - GH - SEP - nT * RH - SEP - ATH - CHH
    band = ax(LX, body_bot - SEP * 2 - S1H - SEP - CBH, MW, z_top - body_bot + SEP * 2 + S1H + SEP + CBH, (a, b)); band.set_ylim(0, 1); band.axvspan(za, zb, color=style.HIGHLIGHT, lw=0); band.set_zorder(-5)
    # genes
    def genes(A, lim, u, names):
        for q, i, s, e, c in GL:
            yy = -i; s, e = max(q["s"], lim[0]), min(q["e"], lim[1])
            if s >= e: continue
            col = N.ink if q["name"] == g else N.mid; A.plot([s, e], [yy, yy], color=col, lw=.6, zorder=2, solid_capstyle="butt")
            for (x0, x1), hh in [(v, .11) for v in q["exons"]] + [(v, .2) for v in q["cds"]]:
                x0, x1 = max(x0, lim[0]), min(x1, lim[1])
                if x0 < x1: A.add_patch(Rectangle((x0, yy - hh), max(x1 - x0, u * .15), 2 * hh, color=col, lw=0, zorder=3))
            t0 = q["s"] if q["strand"] == "+" else q["e"]
            if lim[0] <= t0 <= lim[1]:
                d = 1 if q["strand"] == "+" else -1; A.plot([t0, t0, t0 + d * 1.3 * u], [yy, yy + .34, yy + .34], color=col, lw=.5, zorder=3); A.plot([t0 + d * 1.3 * u], [yy + .34], marker=">" if d > 0 else "<", ms=1.8, color=col, mew=0, zorder=3)
            if names: A.text(c, yy - .25, q["name"], ha="center", va="top", fontsize=6 if q["name"] == g else 5, fontstyle="italic", fontweight="bold" if q["name"] == g else "normal", color=col if q["name"] == g else N.dark)
        A.set_ylim(-len(lanes) + .36, .5)
    y -= GH; genes(ax(LX, y, MW, GH, (a, b)), (a, b), mm, True); genes(ax(ZX, y, ZW, GH, (za, zb)), (za, zb), (zb - za) / ZW, False); txt(LX - 1.5, y + GH / 2, "Genes", ha="right"); y -= SEP
    # TF rows
    zl = max(4, np.ceil(max([abs(v) for v in k["z"].values() if v is not None] + [0]))); y0 = y
    ka = ax(KX, y - nT * RH, KW, nT * RH, (-zl, zl)); ka.set_ylim(nT, 0); ka.axvline(0, color=N.mid, lw=.5)
    for v in (-2, 2): ka.axvline(v, color=N.light, lw=.5, ls=(0, (2, 1.5)))
    CUT = []
    for i, t in enumerate(show):
        y -= RH; A = ax(LX, y + .4, MW, RH - .8, (a, b)); xx, v = pile(t, g, a, b, 700); m = v.max() or 1; top = xx[v.argmax()]; m2 = v[np.abs(xx - top) > 2500].max(); cut = m > 3 * m2 > 0
        if cut: full, m = m, 1.3 * m2; CUT.append(t)
        A.fill_between(xx, 0, np.minimum(v, m), color=CO[t], lw=0, step="mid"); A.set_ylim(0, m * 1.32)
        if cut:
            A.axhspan(m * .74, m * .84, xmin=max(0, (top - a) / (b - a) - .012), xmax=(top - a) / (b - a) + .012, color="white", lw=0, zorder=4)
            sd = [v[(xx > top + 1.3 * mm) & (xx < top + 5 * mm)], v[(xx < top - 1.3 * mm) & (xx > top - 5 * mm)]]; fr = (top - a) / (b - a); rt = fr < .06 or (fr < .94 and sd[0].max() <= sd[1].max()); A.text(top + (1 if rt else -1) * 1.3 * mm, m * .98, f"{full:.1f}" if full < 10 else f"{full:.0f}", ha="left" if rt else "right", va="top", fontsize=4.8, color=CO[t], zorder=5); A.axhline(0, color=CO[t], lw=.3)
        for p in {s["pos"] for s in k["summits"] if s["tf"] == t}: A.plot([p, p], [m * 1.12, m * 1.32], color=N.ink, lw=.6, solid_capstyle="butt")
        txt(LX - 5.2, y + RH / 2, t, ha="right", color=CO[t], fontweight="bold", fontsize=6.5); txt(LX - .8, y + RH - 1.3, f"{m:.1f}" if m < 10 else f"{m:.0f}", ha="right", fontsize=4.8, color=N.dark)
        Z_ = ax(ZX, y + .4, ZW, RH - .8, (za, zb)); xx, v = pile(t, g, za, zb, 200); m = v.max() if v.max() > m else m; txt(ZX - .8, y + RH - 1.3, f"{m:.1f}" if m < 10 else f"{m:.0f}", ha="right", fontsize=4.8, color=N.dark); Z_.fill_between(xx, 0, v, color=CO[t], lw=0, alpha=.85, step="mid"); Z_.set_ylim(-.36 * m, m * 1.32); Z_.axhline(0, color=CO[t], lw=.3)
        for s in {s["pos"] for s in k["summits"] if s["tf"] == t and za <= s["pos"] < zb}: Z_.plot([s, s], [m * 1.06, m * 1.32], color=N.ink, lw=.7, solid_capstyle="butt")
        for r in MH[(MH.gene == g) & (MH.tf == t) & MH.best].itertuples(): Z_.add_patch(Rectangle((r.s, -.33 * m), r.e - r.s, .26 * m, facecolor=N.ink, lw=0, zorder=4))
        zz = k["z"].get(t)
        if zz is None: ka.text(0, i + .5, "no KD data", ha="center", va="center", fontsize=4.8, color=N.mid, bbox=dict(fc="white", ec="none", pad=.4))
        else:
            c = UP if zz > 0 else DN; hit = abs(zz) >= 2; ka.add_patch(Rectangle((min(0, zz), i + .25), abs(zz), .5, facecolor=c if hit else "#D5D5D5", lw=0, zorder=3))
            if hit: ka.text(-np.sign(zz) * zl * .06, i + .5, f"{zz:+.1f}".replace("-", "−"), ha="right" if zz > 0 else "left", va="center", fontsize=4.8, color=c, zorder=4, bbox=dict(fc="white", ec="none", pad=.3))
    for v in (-2, 0, 2): ka.text(v, nT + .12, str(v).replace("-", "−"), ha="center", va="top", fontsize=4.8, color=N.dark)
    y -= SEP
    # ATAC, ChromHMM
    y -= ATH
    for x0, w, l0, l1, nb in ((LX, MW, a, b, 700), (ZX, ZW, za, zb, 200)):
        A = ax(x0, y + .4, w, ATH - .8, (l0, l1)); xx, v = pile("ATAC", g, l0, l1, nb); A.fill_between(xx, 0, v, color=N.mid, lw=0, step="mid"); A.set_ylim(0, v.max() * 1.1)
        if x0 == LX: txt(LX - .8, y + ATH - 1.2, f"{v.max():.1f}", ha="right", fontsize=4.8, color=N.dark)
        C_ = ax(x0, y - CHH + .3, w, CHH - .6, (l0, l1)); C_.set_ylim(0, 1)
        for r in CH[CH.gene == g].itertuples():
            s, e = max(r.s, l0), min(r.e, l1)
            if s < e: C_.add_patch(Rectangle((s, 0), e - s, 1, color=HM[HMM[r.state]], lw=0))
    txt(LX - 5.2, y + ATH / 2, "ATAC", ha="right", color=N.dark); txt(LX - 1.5, y - CHH / 2, "ChromHMM", ha="right", fontsize=5.5, color=N.dark); y -= CHH + SEP * 2
    # layers
    def box(y0, h, s, w=LX - 3.5): q = ax(1, y0, w, h); q.add_patch(Rectangle((0, 0), 1, 1, transform=q.transAxes, color="#33414E", lw=0)); q.text(.5, .5, s, transform=q.transAxes, ha="center", va="center", color="white", fontsize=6, fontweight="bold", linespacing=1.15)
    def arcs(A, L):
        mxd = max([abs(q - p) for p, q, *_ in L], default=1); A.set_ylim(0, 1.06)
        for p, q, t, lw in sorted(L, key=lambda r: (-r[3], -abs(r[1] - r[0]))): th = np.linspace(0, np.pi, 80); A.plot((p + q) / 2 - (q - p) / 2 * np.cos(th), (.08 + .92 * (abs(q - p) / mxd) ** .6) * np.sin(th), color=CO[t], lw=lw, alpha=.85, solid_capstyle="round", clip_on=False)
        A.axhline(0, color=N.light, lw=.5)
    lw_ = lambda n: .3 + .1 * min(n, 60) ** .6  # own reads of the element
    y -= S1H; A = ax(LX, y, MW, S1H, (a, b)); arcs(A, [(l["pos"], k["tss"], l["tf"], lw_(l["reads"])) for l in k["links"]]); A.plot([k["tss"]], [0], marker="^", ms=3.2, color=N.ink, mew=0, clip_on=False, zorder=6); box(y, S1H, "Stage 1 links\n(per-TF ABC)"); y -= SEP
    y -= CBH; A = ax(LX, y, MW, CBH, (a, b)); arcs(A, [(r["m1"], r["m2"], r["tf"], 1.1) for r in k["arcs"]]); box(y, CBH, "Coordinated\nbinding"); y -= SEP
    y -= PRH; A = ax(LX, y, MW, PRH, (0, MW)); A.set_ylim(0, PRH); box(y, PRH, "TF\npairs", 7.5); R_, HB = .62, 1.15  # dot radius and half bar, mm
    for j, d in enumerate(PR):
        yy = PRH - .6 - PLH * (j + .5); A.axhline(yy, color="#ECECEC", lw=.4, zorder=0); x = []
        for p in d["at"]:
            if x and p - x[-1][-1] < 2000: x[-1].append(p)
            else: x.append([p])
        x = [(np.mean(q) - a) / mm for q in x]
        for _ in range(300):  # marks of one line never overlap
            for i in range(len(x)): x[i] = min(max(x[i], HB + R_), MW - HB - R_)
            for i in range(len(x) - 1):
                o = x[i] + 2 * (HB + R_) + .5 - x[i + 1]
                if o > 0: x[i] -= o / 2; x[i + 1] += o / 2
        for c in x:
            A.plot([c - HB, c + HB], [yy, yy], color="#9A9A9A", lw=1.3, zorder=2, solid_capstyle="butt")
            for dx, t in ((-HB, d["a"]), (HB, d["b"])): A.add_patch(Ellipse((c + dx, yy), 2 * R_, 2 * R_, facecolor=CO[t], edgecolor=N.ink if d["kind"] == "known" else "none", lw=.6, zorder=3))
        w2 = txt(LX - 1.2, y + yy, d["b"], ha="right", fontsize=5, color=CO[d["b"]], fontweight="bold"); f.canvas.draw(); x1 = w2.get_window_extent().x0 / f.bbox.width * W
        w1 = txt(x1, y + yy, "–", ha="right", fontsize=5, color=N.dark); x1 = w1.get_window_extent().x0 / f.bbox.width * W; txt(x1, y + yy, d["a"], ha="right", fontsize=5, color=CO[d["a"]], fontweight="bold")
    # right column below the tracks: keys
    ky = body_bot - 4.5; txt(ZX, ky, "ChromHMM", ha="left", fontsize=5.5, fontweight="bold"); pres = {HMM[s] for s in CH[CH.gene == g].state}
    for key, lab in HL:
        if key in pres: ky -= 2.9; f.add_artist(Rectangle((ZX / W, (ky - .8) / H), 2.4 / W, 1.6 / H, color=HM[key], lw=0, transform=f.transFigure)); txt(ZX + 3.4, ky, lab, ha="left", fontsize=5.3)
    ky -= 4.2
    f.add_artist(plt.Line2D([(ZX + 1.2) / W] * 2, [(ky - .8) / H, (ky + .8) / H], color=N.ink, lw=.7, transform=f.transFigure)); txt(ZX + 3.4, ky, "Peak summit", ha="left", fontsize=5.3); ky -= 2.9
    f.add_artist(Rectangle((ZX / W, (ky - .5) / H), 2.4 / W, 1.0 / H, color=N.ink, lw=0, transform=f.transFigure)); txt(ZX + 3.4, ky, "TF's own motif", ha="left", fontsize=5.3); ky -= 2.9
    f.add_artist(plt.Line2D([(ZX + 1.2) / W], [ky / H], marker="^", ms=3.2, color=N.ink, mew=0, transform=f.transFigure)); txt(ZX + 3.4, ky, f"{g} TSS", ha="left", fontsize=5.3)
    ky -= 2.9
    for dx, n in ((0, 5), (1.4, 60)): f.add_artist(plt.Line2D([(ZX + dx) / W, (ZX + dx + 1.1) / W], [ky / H] * 2, color=N.ink, lw=lw_(n), transform=f.transFigure, solid_capstyle="butt"))
    txt(ZX + 3.4, ky, "Stage 1 link, 5 and 60+ own reads", ha="left", fontsize=5.3)
    if PR:
        ky -= 2.9; kn = any(d["kind"] == "known" for d in PR)
        def pk_(ky, ec, lab):
            f.add_artist(plt.Line2D([(ZX + .6) / W, (ZX + 2.1) / W], [ky / H] * 2, color="#9A9A9A", lw=1.3, transform=f.transFigure, zorder=2))
            for dx in (.6, 2.1): f.add_artist(Ellipse(((ZX + dx) / W, ky / H), 1.2 / W, 1.2 / H, facecolor="#5F6B75", edgecolor=ec, lw=.6, transform=f.transFigure, zorder=3))
            txt(ZX + 3.4, ky, lab, ha="left", fontsize=5.3)
        pk_(ky, "none", "TF pair, shared element")
        if kn: ky -= 2.9; pk_(ky, N.ink, "Known pair")
    style.save(f, f"{B}/plots", g, png_dpi=300); print(k["drawn"], g, "height mm", round(H, 1), "arcs", len(k["arcs"]), "links", len(k["links"]))
for k in PK: fig_(k)
print("done")
