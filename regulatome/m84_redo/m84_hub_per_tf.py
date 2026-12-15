# m84 (SPEC.md, "Hub browser, one row per TF"): chr19 hub window, per TF its Hi-C supported coordinated-binding edges, its ABC links and the fold change of every tested gene after its knockdown.
# Frame, ChromHMM and genes come from the Figure 3 browser (paper_figures/figure3/panels/se_browser.py, read and changed in memory; no Figure 3 file is written).
import sys; sys.argv = ["x"]; _f = "/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_edge_multiplicity.py"; _s = open(_f).read(); exec(_s[:_s.index('\nif __name__ == "__main__":')])
from pathlib import Path
NT = 6; W0_, W1_ = 430000, 1950000; PLO = f"{R}/m84_redo/plots/own_top1000/hubs"; OD = f"{R}/m84_redo/out/own_top1000/hubs/per_tf"; [os.makedirs(x, exist_ok=True) for x in (PLO, OD)]; F3 = Path(f"{R}/../paper_figures/figure3")
Z19 = pd.read_csv(f"{OUTD}/chr19_edge_TF.tsv", sep="\t"); SU = "same|own, all links"; Z19 = Z19[Z19[SU].isin([True, False])]; M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); Q = np.load(f"{R}/m84_redo/out/target_rules/target_rules.npz", allow_pickle=True); T8 = list(M8["tfs"].astype(str)); G8 = M8["genes"].astype(str); assert (G8 == np.array(UG[:len(G8)]).astype(str)).all() and (Q["tfs"].astype(str) == np.array(T8)).all()
PF = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True)["lfc"]; cnt = Z19.groupby("TF").agg(edges=("se", "size"), red=(SU, "sum")).reset_index(); cnt["kd"] = cnt["TF"].isin(T8); cnt = cnt.sort_values(["edges", "red", "TF"], ascending=[False, False, True]); print("@@EDGES"); print(cnt.to_string(index=False)); TOP = list(cnt["TF"][:NT]); rk = np.load(f"{R}/m84_redo/out/list_rules/ranks.npz", allow_pickle=True)
mid_ = lambda q: sum(map(int, q.split(":")[1].split("-"))) / 2; inw = (cc[:n] == "chr19") & (tp[:n] >= W0_) & (tp[:n] <= W1_); DT, OUTR, GR_ = {}, [], []
for t in TOP:
    z = Z19[Z19["TF"] == t]; E_ = [(*sorted((mid_(SEE.reg_a[k]), mid_(SEE.reg_b[k]))), bool(v)) for k, v in zip(z["se"], z[SU])]; _, LK = links(t); g, s_, e_ = LK["own, all links"]; a = P79.index(t); keep = KO[a][g] > 0; w = inw[g] & (cc[g] == "chr19") & (s_ >= W0_) & (e_ <= W1_); g, s_, e_, keep = g[w], s_[w], e_[w], keep[w]
    LN = [((x + y) / 2, tp[j], bool(k)) for j, x, y, k in zip(g, s_, e_, keep)]; B_ = []; lk = np.unique(g)
    if t in T8:
        i = T8.index(t)
        for j in np.flatnonzero(inw[:len(G8)]):
            if M8["OK"][i, j]: B_.append((tp[j], float(PF[i, j]), abs(float(M8["Z"][i, j])) >= 2.5, G8[j], j in lk, bool(KO[a][j] > 0)))
    DT[t] = (E_, LN, B_); b = pd.DataFrame(B_, columns=["TSS", "lfc", "hit", "gene", "linked", "top1000"]); GR_.append(b.assign(TF=t, fold=2 ** b["lfc"])); o = b.iloc[np.argsort(-b["lfc"].abs().values)[:3]]
    OUTR.append(dict(TF=t, edges=len(E_), edges_with_link=sum(x[2] for x in E_), links=len(LN), links_top1000=int(keep.sum()), linked_genes=len(lk), linked_top1000=len(np.unique(g[keep])), tested_genes=len(b), linked_tested=int(b["linked"].sum()), linked_hits=int((b["linked"] & b["hit"]).sum()), top_tested=int(b["top1000"].sum()), top_hits=int((b["top1000"] & b["hit"]).sum()), other_tested=int((~b["linked"]).sum()), other_hits=int((~b["linked"] & b["hit"]).sum()), hit_genes=", ".join(f"{x} {2 ** y:.2f}{'' if l_ else ' (not linked)'}" for x, y, h, l_ in zip(b["gene"], b["lfc"], b["hit"], b["linked"]) if h), largest=", ".join(f"{x} {2 ** y:.2f}" for x, y in zip(o["gene"], o["lfc"]))))
OUTR = pd.DataFrame(OUTR); GR_ = pd.concat(GR_); print("@@ROWS"); print(OUTR.to_csv(sep="|", index=False)); OUTR.to_csv(f"{OD}/rows.tsv", sep="\t", index=False); GR_.round(4).to_csv(f"{OD}/gene_fold_changes.tsv", sep="\t", index=False)
HITG = set(GR_["gene"][GR_["hit"]]); LIM = max(.5, GR_["lfc"].abs().max() * 1.05); print("largest |log2 fold change|", round(LIM / 1.05, 3), "genes passing in any row", sorted(HITG))
CT_ = dict(HOXC9="#8C5A2B", ETS2="#B0307A", FLYWCH1="#1F7A8C", ZNF746="#4A4E9E", RBBP4="#2F6B3A"); RED, GREY, BLUE, LB, UP, DN, UPp, DNp = "#C8553D", "#BDBDBD", "#24508F", "#9DB9DE", "#C8553D", "#3B6FB6", "#EBC2B8", "#BBCDE6"
HE_, HL, HB, GAP = .46, .46, .46, .12
def rows_(fig, Lx, AW, H, S, y, se, TFC):
    import matplotlib.ticker as mt
    first = None
    for t in TOP:
        E_, LN, B_ = DT[t]; col = {**CT_, **TFC}[t]; col = "#444444" if t in ("MBD3", "MLX") else col
        ax = fig.add_axes([Lx, (y - HE_) / H, AW, HE_ / H], sharex=first); first = first or ax; se(ax)
        for a, b, red in sorted(E_, key=lambda x: x[2]): q = np.linspace(a, b, 120) / 1e6; h = min(1, .15 + .85 * (b - a) / .86e6); ax.plot(q, h * np.sin(np.pi * (q - q[0]) / (q[-1] - q[0])), color=RED if red else GREY, lw=(1.9 if red else 1.1) * S, zorder=4 if red else 3)
        ax.set_ylim(0, 1.08); ax.set_axis_off(); fig.text(Lx - .006 * AW, (y - HE_) / H, t, ha="right", va="center", fontstyle="italic", fontweight="bold", color=col); y -= HE_
        ax = fig.add_axes([Lx, (y - HL) / H, AW, HL / H], sharex=first); se(ax); ax.axhline(0, color="#222222", lw=.5 * S, zorder=5)
        for a, b, k in sorted(LN, key=lambda x: x[2]):
            a, b = sorted((a, b))
            if b - a < 100: continue
            q = np.linspace(a, b, 120) / 1e6; h = min(1, .1 + .9 * (b - a) / 1.1e6); ax.plot(q, -h * np.sin(np.pi * (q - q[0]) / (q[-1] - q[0])), color=BLUE if k else LB, lw=(1.2 if k else .45) * S, alpha=1 if k else .8, zorder=4 if k else 2)
        ax.set_ylim(-1.08, 0); ax.set_axis_off(); y -= HL + .03
        ax = fig.add_axes([Lx, (y - HB) / H, AW, HB / H], sharex=first); se(ax); ax.axhline(0, color="#222222", lw=.5 * S, zorder=5)
        for x, v, hit, *_ in sorted(B_, key=lambda r: r[2]): ax.bar(x / 1e6, v, .0052, color=(UP if v > 0 else DN) if hit else (UPp if v > 0 else DNp), lw=0, zorder=4 if hit else 3)
        ax.set_ylim(-LIM, LIM); ax.spines["bottom"].set_visible(False); ax.tick_params(bottom=False, labelbottom=False); ax.yaxis.set_major_locator(mt.FixedLocator([-.5, 0, .5])); ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, _: f"{2 ** v:.2f}".rstrip("0").rstrip("."))); ax.tick_params(axis="y", labelsize=7, length=2, pad=1.5); ax.spines["left"].set_bounds(-.5, .5); fig.text(Lx - .062 * AW, (y - HB / 2) / H, "Fold\nchange", ha="right", va="center", fontsize=7, linespacing=.95); y -= HB + GAP
    return first, y
s = (F3 / "panels/se_browser.py").read_text()
def r(a, b):
    global s
    assert s.count(a) == 1, (s.count(a), a); s = s.replace(a, b)
HT = .30 + NT * (HE_ + HL + .03 + HB + GAP) + 2.05
r("W0, H = 9.75, 4.87", f"W0, H = 9.75, {HT}"); r("F_LAB, F_SMALL, F_MINOR = 7.0, 6.0, 5.5", "F_LAB, F_SMALL, F_MINOR = 8.0, 7.0, 7.0"); r("LX = 0.93", "LX = 1.0"); r("HERE = Path(__file__).resolve().parents[1]", f"HERE = Path({str(F3)!r})")
i, j = s.index("    # Hi-C triangle\n"), s.index("    # ChromHMM\n"); s = s[:i] + '''    def se_only(a):
        a.axvspan((SE0 - 2500) / 1e6, (SE1 + 2500) / 1e6, color=BAND_SE, lw=0, zorder=0.5)
        for x in (SE0 - 2500, SE1 + 2500):
            a.axvline(x / 1e6, color="#B38F00", lw=0.5 * S, zorder=0.6)

    stripes = se_only
    fig.text(Lx, (H - 0.04) / H, f"chr19:{L0 + 1:,}–{XR:,} (hg38)", ha="left", va="top", fontsize=F_LAB, fontweight="bold")
    first, y_t = XROWS(fig, Lx, AW, H, S, H - 0.30, se_only, TFC)
    first.set_xlim(*XL)

''' + s[j:]
r("y_c = y_t - len(ORDER) * rh - 0.17", "y_c = y_t - 0.12"); r('J["prio"] = [0 if g in prom else 2 for g in J.name2]', 'J["prio"] = [0 if g in XHIT else 2 for g in J.name2]'); r("c_ = (a_ + b_) / 2", "c_ = min((a_ + b_) / 2, XL[1] - w_ / 2 - 0.001)"); r("y_g, NR = 0.61, 3", "y_g, NR = 0.61, 4")
i, j = s.index("    for c_, l_, wd_ in [(GCOL"), s.index("    for a_ in fig.axes:"); s = s[:i] + '''    for c_, l_, wd_ in [(GCOL["enhancer"], "Enhancer", 0.10), (GCOL["TSS/flank"], "TSS/flank", 0.10), (GCOL["transcribed"], "Transcribed", 0.115), (GCOL["repressed"], "Repressed", 0.11), (BAND_SE, "Super-enhancer", 0.145)]:
        fig.add_artist(plt.Rectangle((kx, (0.1 - 0.045) / H), 0.014 * W0 / W, 0.09 / H, transform=fig.transFigure, color=c_, lw=0)); fig.text(kx + 0.019 * W0 / W, 0.1 / H, l_, va="center", fontsize=F_SMALL); kx += wd_ * W0 / W
    for y_, K_ in ((-0.1, XKEY1), (-0.3, XKEY2)):
        kx = 0.008
        for c_, l_, wd_, ln in K_:
            fig.add_artist(plt.Line2D([kx, kx + 0.022 * W0 / W], [y_ / H] * 2, transform=fig.transFigure, color=c_, lw=1.8 * S) if ln else plt.Rectangle((kx, (y_ - 0.045) / H), 0.014 * W0 / W, 0.09 / H, transform=fig.transFigure, color=c_, lw=0)); fig.text(kx + (0.028 if ln else 0.019) * W0 / W, y_ / H, l_, va="center", fontsize=F_SMALL); kx += wd_ * W0 / W
''' + s[j:]
r('style.save(fig, out, "se_browser", bbox_inches="tight", pad_inches=0.01)', 'fig.savefig(f"{out}/se_hub_chr19_per_tf_edges_abc_knockdown.png", dpi=400, bbox_inches="tight", pad_inches=0.03)')
g_ = dict(__name__="fig3_browser_copy", __file__=str(F3 / "panels/se_browser.py"), XROWS=rows_, XHIT=HITG, XKEY1=[(RED, "Coordinated binding edge with an ABC link", .36, 1), (GREY, "Other edge", .165, 1), (BLUE, "ABC link, top 1,000 genes", .25, 1), (LB, "Other ABC link", .12, 1)], XKEY2=[(UP, "Up after knockdown, |z| ≥ 2.5", .25, 0), (DN, "Down, |z| ≥ 2.5", .155, 0), (UPp, "Up, |z| < 2.5", .14, 0), (DNp, "Down, |z| < 2.5", .12, 0)]); exec(compile(s, "se_browser_per_tf", "exec"), g_); g_["main"](F3 / "source_data", PLO); print("done")
