# m84 (SPEC.md, "Added: all tested genes as another box"): the boxes of m84_all_genes_box.py, one figure for each TF and one for all 19. usage: now | contact
OP_T = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_all_genes_box.py").read(); exec(OP_T[:OP_T.index("f, a = plt.subplots(figsize=(28")])
OP_N = "all_genes_box_same_genes_in_control_cells_" + dict(now="all_links", contact="contact_at_least_1.5_times_typical")[SG] + "_one_plot_per_TF"; OP_D = f"{PI}/{OP_N}"; os.makedirs(OP_D, exist_ok=True); pl = lambda n, w: f"{n:,} {w}" + ("" if n == 1 else "s")
for t in T_:
    f, a = plt.subplots(figsize=(11.2, 7)); f.subplots_adjust(left=.097, right=.988, top=.9, bottom=.235); W = []; tr = a.get_xaxis_transform()
    for j, (n, _, c, d) in enumerate(S):
        for o in (0, 1):
            v = C20[n, t][0] if o else B[n, t]; u = 2.3 * j + o; W += list(np.percentile(v, (5, 95))) if len(v) >= 5 else list(v)
            if len(v) < 5: a.plot([u] * len(v), v, "o", ms=9, mfc="white" if o else c, mec=c, mew=2, zorder=3)
            else: p = np.percentile(v, (5, 25, 50, 75, 95)); a.plot([u, u], [p[0], p[4]], color=c, lw=2.4, solid_capstyle="butt", zorder=2); a.add_patch(plt.Rectangle((u - .34, p[1]), .68, p[3] - p[1], facecolor="white" if o else c, edgecolor=c, lw=2.4, zorder=3)); a.plot([u - .34, u + .34], [p[2]] * 2, color=c if o else "white", lw=2.4, solid_capstyle="butt", zorder=4); a.annotate(f"CV {cv(v):.3f}", (u, p[4]), xytext=(0, 6), textcoords="offset points", ha="center", va="bottom", fontsize=15, color=d)
            a.text(u, -.025, "Control" if o else "Knockdown", transform=tr, ha="center", va="top", fontsize=15)
        a.text(2.3 * j + .5, -.095, n, transform=tr, ha="center", va="top", fontsize=18, color=d, fontweight="bold"); a.text(2.3 * j + .5, -.165, pl(len(B[n, t]), "gene") if n == "All genes" else "No data" if K[n, t] is None else pl(len(B[n, t]), "gene") + "\n" + pl(K[n, t], "peak"), transform=tr, ha="center", va="top", fontsize=15, color=d, linespacing=1.25)
    a.axhline(1, color="#444444", lw=1.1, zorder=1); a.set_yscale("log"); r = np.log(max(W) / min(W)); Y0, Y1 = min(W) * np.exp(-.04 * r), max(W) * np.exp(.09 * r); a.set_ylim(Y0, Y1); sp = .05 if r < .28 else .1; a.yaxis.set_major_locator(matplotlib.ticker.FixedLocator([v for v in np.round(np.arange(.5, 2, sp), 2) if Y0 <= v <= Y1])); a.yaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".")))
    a.set_xlim(-.62, 8.52); a.set_xticks([]); a.tick_params(axis="y", labelsize=15, width=1.3, length=6); a.set_ylabel("Fold change", fontsize=18); [a.spines[k].set_visible(False) for k in ("top", "right")]; [a.spines[k].set_linewidth(1.4) for k in ("left", "bottom")]; a.set_title(LBL[t].replace("(me3)", "(H3K27me3)"), fontsize=22, fontweight="bold", pad=12)
    fn = f"{OP_D}/{t.replace(' ', '_')}.png"; assert not os.path.exists(fn); f.savefig(fn, dpi=200); plt.close(f)
print("@@DIR", OP_D, len(os.listdir(OP_D))); print("done")
