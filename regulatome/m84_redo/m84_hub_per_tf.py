# m84 (SPEC.md, "Hub browser, one row per TF"): chr19 hub window, per TF its Hi-C supported coordinated-binding edges, its ABC links and the fold change of every tested gene after its knockdown.
# Frame, ChromHMM and genes come from the Figure 3 browser (paper_figures/figure3/panels/se_browser.py, read and changed in memory; no Figure 3 file is written).
import sys; sys.argv = ["x"]; _f = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_edge_multiplicity.py"; _s = open(_f).read(); exec(_s[:_s.index('\nif __name__ == "__main__":')])
from pathlib import Path
NT = 6; W0_, W1_ = 430000, 1950000; PLO = f"{R}/m84_redo/plots/own_top1000/hubs"; OD = f"{R}/m84_redo/out/own_top1000/hubs/per_tf"; [os.makedirs(x, exist_ok=True) for x in (PLO, OD)]; F3 = Path(f"{R}/../paper_figures/figure3")
Z19 = pd.read_csv(f"{OUTD}/chr19_edge_TF.tsv", sep="\t"); SU = "same|own, all links"; Z19 = Z19[Z19[SU].isin([True, False])]; M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Q = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); G8 = M8["genes"].astype(str); assert (G8 == np.array(UG[:len(G8)]).astype(str)).all() and (Q["tfs"].astype(str) == np.array(T8)).all()
PF = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]; cnt = Z19.groupby("TF").agg(edges=("se", "size"), red=(SU, "sum")).reset_index(); cnt["kd"] = cnt["TF"].isin(T8); cnt = cnt.sort_values(["edges", "red", "TF"], ascending=[False, False, True]); print("@@EDGES"); print(cnt.to_string(index=False)); TOP = list(cnt[:NT].sort_values(["red", "edges", "TF"], ascending=[False, False, True])["TF"]); rk = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True)
def pull_(t): E = edges(t); return t, links(t)[1]["own, all links"], E[E["se"] >= 0]
def match_(t):  # the links that make an edge of the same TF matched: element on one end, gene start within 5 kb of the other end (rule of support() in m84_edge_multiplicity.py)
    (g, s_, e_), E = DL[t]; o = []
    for q in E.itertuples():
        for (a, b), (c, d) in (((q.s1, q.e1), (q.s2, q.e2)), ((q.s2, q.e2), (q.s1, q.e1))):
            for j in np.flatnonzero((cc[g] == q.c) & (s_ < b) & (e_ > a) & (tp[g] < d + W5) & (tp[g] + 1 > c - W5)): o.append((t, q.se, int(s_[j]), int(e_[j]), int(g[j])))
    return pd.DataFrame(sorted(set(o)), columns=["TF", "se", "s", "e", "g"])
with Pool(4) as p_: DL = {t: (a, b) for t, a, b in p_.map(pull_, sorted(Z19["TF"].unique()))}
ML = pd.concat([match_(t) for t in DL], ignore_index=True)
hv = set(zip(ML["TF"], ML["se"])); assert hv == set(zip(Z19["TF"][Z19[SU]], Z19["se"][Z19[SU]])), "matched edges differ from the overlap table"; print("distinct edges", Z19["se"].nunique(), "matched", len({x for _, x in hv}), "TF-edge pairs", len(Z19), "matched", len(hv)); assert (Z19["se"].nunique(), len({x for _, x in hv})) == (50, 18)
mid_ = lambda q: sum(map(int, q.split(":")[1].split("-"))) / 2; inw = (cc[:n] == "chr19") & (tp[:n] >= W0_) & (tp[:n] <= W1_); DT, OUTR, GR_ = {}, [], []; RK = {t: {(int(x), int(y), int(j)) for x, y, j in zip(q["s"], q["e"], q["g"])} for t, q in ML.groupby("TF")}
for t in TOP:
    z = Z19[Z19["TF"] == t]; E_ = [(*sorted((mid_(SEE.reg_a[k]), mid_(SEE.reg_b[k]))), bool(v)) for k, v in zip(z["se"], z[SU])]; _, LK = links(t); g, s_, e_ = LK["own, all links"]; a = P79.index(t); keep = KO[a][g] > 0; w = inw[g] & (cc[g] == "chr19") & (s_ >= W0_) & (e_ <= W1_); g, s_, e_, keep = g[w], s_[w], e_[w], keep[w]
    LN = [((x + y) / 2, tp[j], bool(k), bool(x - 250 < tp[j] < y + 250)) for j, x, y, k in zip(g, s_, e_, [(int(x), int(y), int(j)) in RK[t] for j, x, y in zip(g, s_, e_)]) if t not in T8 or M8["OK"][T8.index(t), j]]; NOUT = len(g) - len(LN); B_ = []; lk = np.unique(g)
    if t in T8:
        i = T8.index(t)
        for j in np.flatnonzero(inw[:len(G8)]):
            if M8["OK"][i, j]: B_.append((tp[j], float(PF[i, j]), abs(float(M8["Z"][i, j])) >= 2.5, G8[j], j in lk, bool(KO[a][j] > 0)))
    DT[t] = (E_, LN, B_); b = pd.DataFrame(B_, columns=["TSS", "lfc", "hit", "gene", "linked", "top1000"]); GR_.append(b.assign(TF=t, fold=2 ** b["lfc"])); o = b.iloc[np.argsort(-b["lfc"].abs().values)[:3]]
    OUTR.append(dict(TF=t, links_to_untested=NOUT, own_promoter_links=sum(x[3] for x in LN), edges=len(E_), edges_with_link=sum(x[2] for x in E_), links=len(LN), matched_links=len(RK.get(t, ())), linked_genes=len(lk), linked_top1000=len(np.unique(g[keep])), tested_genes=len(b), linked_tested=int(b["linked"].sum()), linked_hits=int((b["linked"] & b["hit"]).sum()), top_tested=int(b["top1000"].sum()), top_hits=int((b["top1000"] & b["hit"]).sum()), other_tested=int((~b["linked"]).sum()), other_hits=int((~b["linked"] & b["hit"]).sum()), hit_genes=", ".join(f"{x} {2 ** y:.2f}{'' if l_ else ' (not linked)'}" for x, y, h, l_ in zip(b["gene"], b["lfc"], b["hit"], b["linked"]) if h), largest=", ".join(f"{x} {2 ** y:.2f}" for x, y in zip(o["gene"], o["lfc"]))))
ALL = "All TFs"; EA = {}; [EA.__setitem__(k, EA.get(k, False) or bool(v)) for k, v in zip(Z19["se"], Z19[SU])]
OTH = {((x + y) / 2, tp[j], False, bool(x - 250 < tp[j] < y + 250)) for t, ((g, s_, e_), _) in DL.items() for j, x, y in zip(g, s_, e_) if inw[j] and cc[j] == "chr19" and x >= W0_ and y <= W1_ and (int(x), int(y), int(j)) not in RK.get(t, ())}; print("All TFs row, other links of the", len(DL), "TFs with an edge:", len(OTH))
DT[ALL] = ([(*sorted((mid_(SEE.reg_a[k]), mid_(SEE.reg_b[k]))), v) for k, v in EA.items()], sorted({((x + y) / 2, tp[j], True, False) for x, y, j in zip(ML["s"], ML["e"], ML["g"])} | OTH), []); RG = {t: {UG[j]: tp[j] for j in (ML["g"] if t == ALL else ML["g"][ML["TF"] == t])} for t in [ALL] + TOP}
print("@@A edges: TF|edge|end a|end b|mid a|mid b|matched"); [print(t, k, SEE.label_a[k], SEE.label_b[k], int(mid_(SEE.reg_a[k])), int(mid_(SEE.reg_b[k])), int(v), sep="|") for t, k, v in zip(Z19["TF"], Z19["se"], Z19[SU])]
print("@@B red links: TF|edge|element mid|gene start|gene"); [print(q.TF, q.se, (q.s + q.e) // 2, int(tp[q.g]), UG[q.g], sep="|") for q in ML.itertuples()]; print("red links drawn per row", {t: sum(x[2] for x in DT[t][1]) for t in [ALL] + TOP}, "distinct per TF", {t: len(RK.get(t, ())) for t in TOP})
for t in TOP: q = pd.DataFrame(DT[t][1], columns=["el", "tss", "k", "own"]); q = q[~q["k"]]; print("@@C", t, len(q), "links", q["el"].nunique(), "elements"); print("; ".join(f"{g_ / 1e3:.1f}: " + " ".join(f"{x / 1e3:.1f}" for x in sorted(set(v["el"]))) for g_, v in q.groupby("tss")))
for t in TOP: print("@@D", t); print(", ".join(f"{g_} {x / 1e3:.1f} {v:+.2f}{'*' if h else ''}" for x, v, h, g_, lk, tq in sorted(DT[t][2])))
OUTR = pd.DataFrame(OUTR); GR_ = pd.concat(GR_); print("@@ROWS"); print(OUTR.to_csv(sep="|", index=False)); OUTR.to_csv(f"{OD}/rows.tsv", sep="\t", index=False); GR_.round(4).to_csv(f"{OD}/gene_fold_changes.tsv", sep="\t", index=False)
J_ = pd.DataFrame(__import__("json").load(open(F3 / "source_data/se_refseq_select.json"))["ncbiRefSeqSelect"]); RT = {x.name2: (x.txStart if x.strand == "+" else x.txEnd) for x in J_.itertuples()}; TE = sorted({(int(a), b) for a, b in zip(GR_["TSS"], GR_["gene"])}); print("@@TSS gene, position used for links and bars, RefSeq Select start, difference"); [print(b, a, RT.get(b), None if b not in RT else a - RT[b]) for a, b in TE if b not in RT or abs(a - RT[b]) > 500]; print("tested genes", len(TE), "closest pairs (bp):", sorted((TE[i + 1][0] - TE[i][0], TE[i][1], TE[i + 1][1]) for i in range(len(TE) - 1))[:8])
HITG = set(GR_["gene"][GR_["hit"]]); tp_old = tp.copy(); [tp.__setitem__(j, RT[UG[j]]) for j in np.flatnonzero(inw) if UG[j] in RT and abs(tp[j] - RT[UG[j]]) > 500]  # check only: same links, gene starts of this window moved to RefSeq Select
MR = pd.concat([match_(t) for t in DL], ignore_index=True)
tp[:] = tp_old; h2 = set(zip(MR["TF"], MR["se"])); print("@@RefSeq starts: edges matched", len({x for _, x in h2}), "of 50; TF-edge pairs", len(h2), "; lost", sorted(hv - h2), "; gained", sorted(h2 - hv)); print(MR[[(a, b) not in hv for a, b in zip(MR["TF"], MR["se"])]].assign(gene=lambda q: [UG[j] for j in q["g"]]).to_string(index=False)); [print("edge", k, SEE.reg_a[k], SEE.reg_b[k]) for k in (0, 49, 52)]
LIM = max(.5, GR_["lfc"].abs().max() * 1.05); print("largest |log2 fold change|", round(LIM / 1.05, 3), "genes passing in any row", sorted(HITG))
CT_ = dict(HOXC9="#8C5A2B", ETS2="#B0307A", FLYWCH1="#1F7A8C", ZNF746="#4A4E9E", RBBP4="#2F6B3A"); RED, GREY, BLUE, LB, UP, DN, UPp, DNp = "#C8553D", "#BDBDBD", "#24508F", "#B4C3D6", "#C8553D", "#3B6FB6", "#EBC2B8", "#BBCDE6"
HE_, HL, HB, GAP, HT_, BW = .50, .50, .50, .20, .66, .0085  # design inches: edges, links, bars, gap, gene names; bar width in Mb
def names_(t):
    B_ = DT[t][2]; o = {g: (x, g, hit, v) for x, v, hit, g, lk, top in B_ if hit or g in RG[t]}; [o.setdefault(g, (x, g, False, 0.)) for g, x in RG[t].items()]; return sorted(o.values())
ROW = [ALL] + TOP; HR_ = {t: HE_ + HL + (HB if t != ALL else 0) + GAP + (HT_ if names_(t) else 0) for t in ROW}; hgt = lambda d: min(1, .15 + .85 * d / .86e6)
def rows_(fig, Lx, AW, H, S, y, se, TFC):
    import matplotlib.ticker as mt
    first = None; mb_in = (W1_ - W0_) / 1e6 / (AW * fig.get_size_inches()[0])
    for t in ROW:
        E_, LN, B_ = DT[t]; col = {**CT_, **TFC, ALL: "#000000"}[t]; col = "#444444" if t in ("MBD3", "MLX") else col; NM = names_(t)
        ax = fig.add_axes([Lx, (y - HE_) / H, AW, HE_ / H], sharex=first); first = first or ax; se(ax); ax.axhline(0, color="#9A9A9A", lw=.4 * S)
        for a, b, red in sorted(E_, key=lambda x: x[2]): q = np.linspace(a, b, 120) / 1e6; h = hgt(b - a); ax.plot(q, h * np.sin(np.pi * (q - q[0]) / (q[-1] - q[0])), color=RED if red else GREY, lw=(1.9 if red else 1.1) * S, zorder=4 if red else 3)
        ax.set_ylim(0, 1.08); ax.set_axis_off(); fig.text(Lx - .006 * AW, (y - HE_) / H, t, ha="right", va="center", fontstyle="normal" if t == ALL else "italic", fontweight="bold", color=col); y -= HE_
        ax = fig.add_axes([Lx, (y - HL) / H, AW, HL / H], sharex=first); se(ax); rg = sorted(set(RG[t].values()))  # links hang below the line that the edges stand on; a matched link has the width and height scale of its edge
        for a, b, k, own in sorted(LN, key=lambda x: x[2]):
            if own and not k: continue
            u = np.linspace(0, 1, 120); ax.plot((a + (b - a) * u) / 1e6, -hgt(abs(b - a)) * np.sin(np.pi * u), color=BLUE if k else "#A6A6A6", lw=(1.9 if k else .25 if t == ALL else .5) * S, alpha=1 if k else .35 if t == ALL else .75, zorder=4 if k else 2)
        for x in rg: ax.plot([x / 1e6] * 2, [-1.08, 0], color=BLUE, lw=.6 * S, ls=(0, (2, 2)), zorder=3)
        ax.axhline(0, color="#222222", lw=.8 * S, zorder=5, clip_on=False); ax.patch.set_visible(False); ax.set_ylim(-1.08, 0); ax.set_axis_off(); y -= HL
        if t != ALL:
            ax = fig.add_axes([Lx, (y - HB) / H, AW, HB / H], sharex=first); se(ax); ax.axhline(0, color="#222222", lw=.5 * S, zorder=5)
            for x in rg: ax.plot([x / 1e6] * 2, [-LIM, LIM], color=BLUE, lw=.6 * S, ls=(0, (2, 2)), zorder=1)
            for x, v, hit, g_n, lk, tp_ in sorted(B_, key=lambda r: r[2]): ax.bar(x / 1e6, v, BW, color=(UP if v > 0 else DN) if hit else (UPp if v > 0 else DNp), lw=0, zorder=4)
            ax.set_ylim(-LIM, LIM); ax.spines["bottom"].set_visible(False); ax.tick_params(bottom=False, labelbottom=False); ax.yaxis.set_major_locator(mt.FixedLocator([-.5, 0, .5])); ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{2 ** v:.2f}".rstrip("0").rstrip("."))); ax.tick_params(axis="y", labelsize=7, length=2, pad=1.5); ax.spines["left"].set_bounds(-.5, .5); fig.text(Lx - .052 * AW, (y - HB / 2) / H, "Fold\nchange", ha="right", va="center", fontsize=7, linespacing=.95); y -= HB
        if NM:
            ax = fig.add_axes([Lx, (y - HT_) / H, AW, HT_ / H], sharex=first); ax.set_axis_off(); ax.set_ylim(0, 1); X0 = np.array([n[0] for n in NM]) / 1e6; sp_ = .118 * mb_in; X = X0.copy()
            for _ in range(4000):  # names side by side, at least one line height apart, as close to their gene as possible
                d = np.diff(X); k = np.flatnonzero(d < sp_ - 1e-9)
                if not len(k): break
                for q in k: m = (sp_ - (X[q + 1] - X[q])) / 2; X[q] -= m; X[q + 1] += m
                X = np.clip(X, W0_ / 1e6 + sp_ / 2, W1_ / 1e6 - sp_ / 2)
            for (x, g_n, hit, v), a, b in zip(NM, X0, X): ax.plot([a, a, b, b], [1, .94, .84, .80], color="#8A8A8A", lw=.45 * S, clip_on=False); ax.text(b, .78, g_n, rotation=90, ha="center", va="top", fontsize=7, fontstyle="italic", fontweight="bold" if hit else "normal", color=(UP if v > 0 else DN) if hit else "#222222")
            y -= HT_
        y -= GAP
    return first, y
s = (F3 / "panels/se_browser.py").read_text()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
HT = .30 + sum(HR_.values()) + 2.25
r("W0, H = 9.75, 4.87", f"W0, H = 9.75, {HT}"); r("F_LAB, F_SMALL, F_MINOR = 7.0, 6.0, 5.5", "F_LAB, F_SMALL, F_MINOR = 8.0, 7.0, 7.0"); r("LX = 0.93", "LX = 1.0"); r("AW0 = 8.72 * (XR - L0) / (L1 - L0)", "AW0 = 8.68"); r("HERE = Path(__file__).resolve().parents[1]", f"HERE = Path({str(F3)!r})")
i, j = s.index("    # Hi-C triangle\n"), s.index("    # ChromHMM\n"); s = s[:i] + '''    def se_only(a):
        a.axvspan((SE0 - 2500) / 1e6, (SE1 + 2500) / 1e6, color=BAND_SE, lw=0, zorder=0.5)
        for x in (SE0 - 2500, SE1 + 2500):
            a.axvline(x / 1e6, color="#B38F00", lw=0.5 * S, zorder=0.6)

    stripes = se_only
    fig.text(Lx, (H - 0.04) / H, f"chr19:{L0 + 1:,}–{XR:,} (hg38)", ha="left", va="top", fontsize=F_LAB, fontweight="bold")
    first, y_t = XROWS(fig, Lx, AW, H, S, H - 0.30, se_only, TFC)
    first.set_xlim(*XL)

''' + s[j:]
r("y_c = y_t - len(ORDER) * rh - 0.17", "y_c = y_t - 0.12"); r("    # RefSeq genes:", """    axt = fig.add_axes([Lx, (y_c - 0.2) / H, AW, 0.14 / H], sharex=first)
    stripes(axt); axt.set_ylim(0, 1); axt.set_axis_off(); axt.axhline(0, color=INK, lw=0.8 * S)
    for x, g_n in XTSS: axt.plot([x / 1e6] * 2, [0, 0.9], color=INK if g_n in XHIT else "#7A7A7A", lw=(1.3 if g_n in XHIT else 0.8) * S, zorder=3)
    axt.text(-0.006, 0.4, "Gene starts", transform=axt.transAxes, ha="right", va="center", fontsize=F_SMALL)
    y_c -= 0.2
    # RefSeq genes:"""); r('J["prio"] = [0 if g in prom else 2 for g in J.name2]', 'J["prio"] = [0 if g in XHIT else 2 for g in J.name2]'); r("c_ = (a_ + b_) / 2", "c_ = min((a_ + b_) / 2, XL[1] - w_ / 2 - 0.001)"); r("y_g, NR = 0.61, 3", "y_g, NR = 0.61, 4")
i, j = s.index("    for c_, l_, wd_ in [(GCOL"), s.index("    for a_ in fig.axes:"); s = s[:i] + '''    for c_, l_, wd_ in [(GCOL["enhancer"], "Enhancer", 0.10), (GCOL["TSS/flank"], "TSS/flank", 0.10), (GCOL["transcribed"], "Transcribed", 0.115), (GCOL["repressed"], "Repressed", 0.11), (BAND_SE, "Super-enhancer", 0.145)]:
        fig.add_artist(plt.Rectangle((kx, (0.1 - 0.045) / H), 0.014 * W0 / W, 0.09 / H, transform=fig.transFigure, color=c_, lw=0)); fig.text(kx + 0.019 * W0 / W, 0.1 / H, l_, va="center", fontsize=F_SMALL); kx += wd_ * W0 / W
    for y_, K_ in ((-0.1, XKEY1), (-0.3, XKEY2)):
        kx = 0.008
        for c_, l_, wd_, ln in K_:
            fig.add_artist(plt.Line2D([kx + 0.011 * W0 / W], [y_ / H], transform=fig.transFigure, ls="", marker="o", ms=4, mew=0 if c_ == "GENE" else 0.6, mfc=BLUE if c_ == "GENE" else "white", mec=BLUE) if c_ in ("GENE", "ELEM") else plt.Line2D([kx, kx + 0.022 * W0 / W], [y_ / H] * 2, transform=fig.transFigure, color=c_, lw=1.8 * S) if ln else plt.Rectangle((kx, (y_ - 0.045) / H), 0.014 * W0 / W, 0.09 / H, transform=fig.transFigure, fc="#D9D9D9" if c_ == "TOP" else "white" if c_ == "OPEN" else c_, ec="black" if c_ == "TOP" else "#8A8A8A" if c_ == "OPEN" else c_, lw=0.6 if c_ in ("TOP", "OPEN") else 0)); fig.text(kx + (0.028 if ln else 0.019) * W0 / W, y_ / H, l_, va="center", fontsize=F_SMALL); kx += wd_ * W0 / W
''' + s[j:]
r('style.save(fig, out, "se_browser", bbox_inches="tight", pad_inches=0.01)', 'fig.savefig(f"{out}/se_hub_chr19_per_tf_edges_abc_knockdown.png", dpi=400, bbox_inches="tight", pad_inches=0.03)')
g_ = dict(__name__="fig3_browser_copy", __file__=str(F3 / "panels/se_browser.py"), XROWS=rows_, XHIT=HITG | set(RG[ALL]), XTSS=TE, BLUE=BLUE, XKEY1=[(RED, "Coordinated binding edge with a matching ABC link", .36, 1), (BLUE, "Matching ABC link", .165, 1), (GREY, "Other edges (above) and ABC links (below)", .33, 1)], XKEY2=[(UP, "Up, |z| ≥ 2.5", .125, 0), (DN, "Down, |z| ≥ 2.5", .15, 0), (UPp, "Up, |z| < 2.5", .125, 0), (DNp, "Down, |z| < 2.5", .15, 0)]); exec(compile(s, "se_browser_per_tf", "exec"), g_); g_["main"](F3 / "source_data", PLO); print("done")
