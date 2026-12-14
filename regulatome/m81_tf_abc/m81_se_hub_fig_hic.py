# m81 amendment 10 (SPEC.md): browser view of the super-enhancer hub, Hi-C supported edges only, corrected overlap rule. Reads out/se_hub_fig/*.tsv (m81_se_hub_fig_data.py, m81_se_hub_audit.py).
# The Figure 3 browser (its own code, read from paper_figures/figure3/panels/se_browser.py and changed in memory; no Figure 3 file is written).
import sys; from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; from matplotlib.lines import Line2D; from matplotlib.patches import Rectangle
R = Path("/work/users/d/y/dyy12/XuLab"); B = R / "regulatome/m81_tf_abc"; D = B / "out/se_hub_fig"; PL = B / "plots"; F3 = R / "paper_figures/figure3"
RG, ED, GN, LA, AU = [pd.read_csv(D / f"{x}.tsv", sep="\t", dtype={"id": str, "id1": str, "id2": str, "end1_id": str, "end2_id": str}, keep_default_na=False) for x in ("regions", "edges", "genes", "links_all", "audit")]
SE = (1248039, 1254347); L0, L1 = 430000, 1950000; RED, OR, GR, BL = "#C8553D", "#D98C1F", "#BDBDBD", "#3B6FB6"; CO = dict(S=RED, G=OR, N=GR); MID = {r.id: ((r.start + r.end) / 2 if r.id != "SE" else sum(SE) / 2) / 1e6 for r in RG.itertuples()}
W = 5000; ED["edge"] = np.arange(len(ED)); g = AU.groupby("edge")[["hic_loop", "R2_5kb", "R2_2.5kb", "R3_5kb", "S2_same_TF"]].max().reindex(ED.edge).fillna(0); assert (g.hic_loop.values == ED.on_loop.values).all(); ED["new"] = np.where(g.R2_5kb.values == 1, "S", np.where(g.S2_same_TF.values == 1, "G", "N")); ED["any"] = g.R3_5kb.values; K = ED[ED.on_loop == 1].copy(); ids = set(K.id1) | set(K.id2)
xy = lambda q: tuple(map(int, q.split(":")[1].split("-"))); dist = lambda t, q: max(0, q[0] - t, t - q[1] + 1); EPG = set(); SUPL = set()  # (region, gene) links that land on the other end of a kept edge, same TF
for a in AU[(AU.hic_loop == 1) & (AU.R2_5kb == 1)].itertuples():
    for u, v, q in ((a.end1_id, a.end2_id, xy(a.end2_region)), (a.end2_id, a.end1_id, xy(a.end1_region))):
        for l in LA[(LA.id == u) & (LA.TF == a.TF)].itertuples():
            if dist(l.TSS, q) <= W and l.gene in a.landing_links.split("; "): EPG.add((u, l.gene)); SUPL.add((u, l.gene, a.TF))
TF_ = {}; [TF_.setdefault(x, set()).update(e.TFs.split(",")) for e in K.itertuples() for x in (e.id1, e.id2)]; LA["own"] = [t in TF_.get(i, ()) for i, t in zip(LA.id, LA.TF)]; LA["support"] = [(i, g_, t) in SUPL for i, g_, t in zip(LA.id, LA.gene, LA.TF)]
IN = LA[LA.id.isin(ids) & LA.own].groupby(["id", "gene", "TSS"], as_index=False).agg(share=("share", "max"), TFs=("TF", lambda x: ",".join(sorted(x)))); EG = {g_ for _, g_ in EPG}; SUP = {g_ for k in K[K.new == "G"].itertuples() for t in k.TFs.split(",") for g_ in set(LA.gene[(LA.id == k.id1) & (LA.TF == t)]) & set(LA.gene[(LA.id == k.id2) & (LA.TF == t)])}; print("kept", K.new.value_counts().to_dict(), "regions", len(ids), "links drawn", len(IN), "of all hub region links", len(LA.drop_duplicates(["id", "gene"])), "behind red edges", sorted(EPG))
# drawn links that end at the other end of a kept edge that is not red
for e in K[K.new != "S"].itertuples():
    for u, v in ((e.id1, e.id2), (e.id2, e.id1)):
        rr = RG[RG.id == v].iloc[0]; q = SE if v == "SE" else (rr.start, rr.end); m = IN[(IN.id == u) & [dist(t, q) <= W for t in IN.TSS]]
        for l in m.itertuples(): print("drawn link on a not-red edge:", u, "->", v, l.gene, "link TFs", l.TFs, "edge TFs", e.TFs)
def edges(ax, z, up=1):
    for e in K.assign(o=K.new.map(dict(N=0, G=1, S=2))).sort_values("o").itertuples(): a, b = sorted((MID[e.id1], MID[e.id2])); q = np.linspace(a, b, 100); h = min(1, .12 + .88 * (b - a) / 1.1); ax.plot(q, h * np.sin(np.pi * (q - a) / (b - a)), color=CO[e.new], lw=dict(N=1.0, G=1.3, S=2.1)[e.new] * z, alpha=dict(N=.9, G=.95, S=1)[e.new], zorder=dict(N=2, G=3, S=4)[e.new])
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
    r("zip(E.pos, E.cls)", "[(p, c) for p, c in zip(E.pos, E.cls) if str(p // 10000) in XKEEP]"); r("W0, H = 9.75, 4.87", "W0, H = 9.75, 5.75"); r("HERE = Path(__file__).resolve().parents[1]", f"HERE = Path({str(F3)!r})")
    i, j = s.index("    for r in HE.assign(o_="), s.index('    label(y3 + 0.26, "Cicero'); s = s[:i] + "    XEDGES(ax2, S * .72)\n" + s[j:]
    r("    # TF coverage tracks\n", '    y3 = y3 - 0.60\n    axl = fig.add_axes([Lx, y3 / H, AW, 0.56 / H], sharex=first)\n    stripes(axl)\n    XLINKS(axl, S * .72)\n    axl.set_axis_off()\n    label(y3 + 0.3, "ABC links\\nto genes", linespacing=0.95)\n\n    # TF coverage tracks\n')
    r('J["prio"] = [0 if g in prom else 2 for g in J.name2]', 'J["prio"] = [0 if g in XEG else 1 if g in XSUP else 2 for g in J.name2]'); r("c_ = (a_ + b_) / 2", "c_ = min((a_ + b_) / 2, XL[1] - w_ / 2 - 0.001)"); r('col = INK if r.prio == 0 else "#666666"', 'col = XRED if r.prio == 0 else INK if r.prio == 1 else "#A0A0A0"')
    # second key line: edges and links
    r("    # bottom key: ChromHMM colours and bands\n", '    kx = 0.008\n    for c_, l_, wd_ in XKEY:\n        fig.add_artist(plt.Line2D([kx, kx + 0.022 * W0 / W], [-0.1 / H] * 2, transform=fig.transFigure, color=c_, lw=1.6 * S))\n        fig.text(kx + 0.028 * W0 / W, -0.1 / H, l_, va="center", fontsize=F_SMALL)\n        kx += wd_ * W0 / W\n    # bottom key: ChromHMM colours and bands\n'); r('"se_browser", bbox_inches', '"se_hub_chr19_fig3_browser_with_abc_hic", bbox_inches')
    g = dict(__name__="fig3_browser_copy", __file__=str(F3 / "panels/se_browser.py"), XEDGES=edges, XLINKS=links, XEG=EG, XSUP=SUP, XRED=RED, XKEEP=ids, XKEY=[(RED, "Hub edge with an ABC link between its ends", .30), (OR, "Ends share an ABC gene", .18), (GR, "Neither", .08), (BL, "ABC link", .1)]); exec(compile(s, "se_browser_with_abc", "exec"), g); g["main"](F3 / "source_data", PL)
form1()
for nm, d in dict(regions=RG[["id", "start", "end", "label", "cls"]].assign(kept=RG.id.isin(ids).astype(int)), kept_edges=K[["id1", "id2", "new", "any", "cls", "TFs"]], dropped=ED[ED.on_loop == 0][["id1", "id2"]], links=IN.assign(supporting=[int((a, b) in EPG) for a, b in zip(IN.id, IN.gene)]).round(3)).items(): print("@@" + nm); print(d.to_csv(sep="\t", index=False)); d.to_csv(D / f"hic_{nm}.tsv", sep="\t", index=False)
print("done")
