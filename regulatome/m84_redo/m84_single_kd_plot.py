# m84 (SPEC.md, "Single knockdowns"), step 2: one panel per perturbed gene.
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_fold_change_boxes.py").read(); exec(s[:s.index("def run(sel, seed)")]); PL = f"{PL}/single_knockdowns"; os.makedirs(PL, exist_ok=True)
N = np.load(f"{O}/single_knockdowns.npz", allow_pickle=True); g = N["genes"].astype(str); ok0 = N["ok"]; OURS = list(N["ours"].astype(str)); oth = [t for t in N["all"].astype(str) if t not in OURS]; e = np.round(np.arange(-1.5, 1.501, .05), 2); DR = np.exp2; ROW = {}
def one(t):
    ok = ok0 & (g != t); l, z, c = N[f"{t}|lfc"], N[f"{t}|z"], N[f"{t}|control"]; d, dz = N[f"{t}|draw_lfc"][:, ok], N[f"{t}|draw_z"][:, ok]; L = np.zeros(len(g), bool)
    if t in OURS: i = list(TF).index(t); L = L0[i] & ok
    return ok, l, z, c, d, dz, L
for t in OURS + oth:
    ok, l, z, c, d, dz, L = one(t); n, la, a, b = N[f"{t}|info"]; k = np.log2(1.25); ROW[t] = dict(target=t, cells=int(n), lanes=int(la), own_fold=(a + .1) / (b + .1), own_kd=a, own_control=b, SD=l[ok].std(), SD_control=d.std(), ratio=l[ok].std() / d.std(), up=int((l[ok] >= k).sum()), up_c=(d >= k).sum() / 10, down=int((l[ok] <= -k).sum()), down_c=(d <= -k).sum() / 10, z25=int((np.abs(z[ok]) >= 2.5).sum()), z25_c=(np.abs(dz) >= 2.5).sum() / 10, z4=int((np.abs(z[ok]) >= 4).sum()), z4_c=(np.abs(dz) >= 4).sum() / 10)
A = pd.DataFrame(ROW.values()); print("@@ALL"); print(A.round(3).to_csv(sep="|", index=False)); REF = list(A[A.target.isin(oth) & (A.cells >= 150)].sort_values("ratio", ascending=False).target[:4]); P = OURS + REF; print("reference targets:", REF)
fmt = lambda x: " ".join(map(str, np.histogram(x, e)[0])) + f" (outside {int((np.abs(x) > 1.5).sum())})"; TOP = []
for t in P:
    ok, l, z, c, d, dz, L = one(t); print("@@", t, "| all:", fmt(l[ok])); print("linked:", fmt(l[L])) if L.any() else None; print("control, 10 draws:", fmt(d.ravel())); q = np.flatnonzero(ok & (c >= 1)); q = q[np.argsort(-np.abs(l[q]))[:5]]; print("top:", ", ".join(f"{g[i]} {2 ** l[i]:.2f} (z {z[i]:.1f}{', linked' if L[i] else ''})" for i in q)); TOP += [dict(target=t, gene=g[i], fold=2 ** l[i], z=z[i], linked=bool(L[i])) for i in q]
    if L.any(): print("linked SD", round(float(l[L].std()), 4), "not linked", round(float(l[ok & ~L].std()), 4), "| |z| >= 2.5 linked", int((np.abs(z[L]) >= 2.5).sum()), "of", int(L.sum()))
with pd.ExcelWriter(f"{O}/single_knockdowns.xlsx", engine="openpyxl") as w: A.round(4).to_excel(w, sheet_name="targets", index=False); pd.DataFrame(TOP).round(3).to_excel(w, sheet_name="largest_changes", index=False); pd.DataFrame({"gene": g[ok0], **{f"{t} {n}": v for t in P for n, v in (("fold change", np.where(g == t, np.nan, 2 ** N[f"{t}|lfc"])[ok0].round(3)), ("z", np.where(g == t, np.nan, N[f"{t}|z"])[ok0].round(2)))}}).to_excel(w, sheet_name="all_genes", index=False)
tk, tl = np.log2([.5, 2 ** -.5, 1, 2 ** .5, 2]), ["0.5", "0.71", "1", "1.41", "2"]; h = e[1] - e[0]; mid = (e[:-1] + e[1:]) / 2; name = lambda t: f"{t} ({int(N[f'{t}|info'][0])} cells)"
f, ax = plt.subplots(3, 4, figsize=(10, 6.6), sharex=True, sharey=True); den = lambda x: np.histogram(x, e)[0] / len(x) * 100
for a, t in zip(ax.ravel(), P):
    ok, l, z, c, d, dz, L = one(t); a.bar(mid, den(l[ok]), h, color="#C9C9C9", lw=0); a.plot(mid, den(d.ravel()), color="black", lw=1.1, ls=(0, (3, 2)))
    if L.any(): a.plot(mid, den(l[L]), color=OR, lw=1.5)
    a.set_title(name(t), fontsize=11); a.set_xlim(-1, 1); a.set_xticks(tk, tl); a.tick_params(labelsize=9)
[a.set_ylabel("Genes (%)", fontsize=11) for a in ax[:, 0]]; f.supxlabel("Fold change after knockdown (knockdown / control)", fontsize=12, y=.012); K = [matplotlib.patches.Patch(color="#C9C9C9"), plt.Line2D([], [], color=OR, lw=1.8), plt.Line2D([], [], color="black", lw=1.2, ls=(0, (3, 2)))]; f.legend(K, ["All other genes", "Linked genes", "Control cells only"], loc="upper center", ncol=3, frameon=False, fontsize=11); f.subplots_adjust(left=.06, right=.985, top=.895, bottom=.105, hspace=.32, wspace=.1); f.savefig(f"{PL}/single_knockdowns_distributions.png", dpi=300); plt.close(f)
f, ax = plt.subplots(3, 4, figsize=(10, 7), sharex=True, sharey=True)
for a, t in zip(ax.ravel(), P):
    ok, l, z, c, d, dz, L = one(t); H = np.abs(z) >= 2.5; y = np.clip(l, -1.98, 1.98); x = c + .01
    for m, co, sz in ((ok & ~L & ~H, "#D5D5D5", 2.5), (ok & L & ~H, "#F0D1A5", 3.5), (ok & ~L & H, "#6E6E6E", 4.5), (ok & L & H, "#B86E00", 7)): a.scatter(x[m], y[m], s=sz, color=co, lw=0, rasterized=True)
    a.axhline(0, color="black", lw=.6); a.set_title(name(t), fontsize=11); a.set_xscale("log"); a.set_ylim(-2, 2); a.set_yticks([-2, -1, 0, 1, 2], ["0.25", "0.5", "1", "2", "4"]); a.tick_params(labelsize=9)
[a.set_ylabel("Fold change", fontsize=11) for a in ax[:, 0]]; f.supxlabel("Expression in control cells (CP10k)", fontsize=12, y=.012); K = [plt.Line2D([], [], color=c, marker="o", ls="", ms=5) for c in ("#D5D5D5", "#6E6E6E", "#F0D1A5", "#B86E00")]; f.legend(K, ["Other genes", "Other genes, |z| ≥ 2.5", "Linked genes", "Linked genes, |z| ≥ 2.5"], loc="upper center", ncol=4, frameon=False, fontsize=11); f.subplots_adjust(left=.07, right=.985, top=.9, bottom=.1, hspace=.3, wspace=.1); f.savefig(f"{PL}/single_knockdowns_by_expression.png", dpi=300); print("done")
