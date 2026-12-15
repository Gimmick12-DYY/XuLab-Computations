# m84 (SPEC.md, "ChIP-seq positive control, boxes"): fold change boxes and CV for ChIP-seq ABC, own binding and old ABC genes, and for genes with a ChIP-seq peak at the promoter; 19 TFs.
import sys; sys.argv = ["x", "chip"]; _h = open("/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal/m85_hg38_fix.py").read(); _w = {"__name__": "x"}; W = "/work/users/d/y/dyy12/XuLab/regulatome/m85_weak_signal"
import re
_w.update(PK=f"{W}/out/hg38_fix/ZNF282_hg38_peaks.narrowPeak", N=f"{W}/out/hg38_fix", re=re); exec(_h[_h.index("def fix(s):"):_h.index("SRC = ")], _w); g = {"__name__": "m85"}; _s = _w["fix"](open(f"{W}/m85_abc.py").read()); exec(_s[:_s.index('if __name__ == "__main__":\n    setup()')], g); peaks, GA_, GB_, GCH, GTS = g["peaks"], g["GA_"], g["GB_"], g["TSSc"].astype(str) if "TSSc" in g else g["TC"].astype(str), g["TS"]
s = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_fold_change_boxes.py").read(); exec(s[:s.index("def run(sel, seed)")]); i0, i1 = s.index("def bx("), s.index("f, a = plt.subplots(figsize=(3.6, 4.4)); bx("); exec(s[i0:i1]); PL = f"{PL}/chip_positive_control"; os.makedirs(PL, exist_ok=True); GN = "#2E7D5B"
M8 = np.load(f"{R}/m84_redo/out/guide_pooling/benchmark_all_cells_guides_pooled.npz", allow_pickle=True); _p = np.load(f"{R}/m84_redo/out/guide_pooling/pooled_fold_changes.npz", allow_pickle=True); F, C = 2.0 ** _p["lfc"].astype(float), _p["control"]  # corrected matrix: cells of all guide pairs pooled
L = np.load(f"{W}/out/hg38_fix/chip_abc_lists.npz", allow_pickle=True); CH = {k.split("|")[1]: L[k] for k in L.files if k.startswith(("a3", "b "))}; G = M8["genes"].astype(str); assert len(CH) == 19 and (L["genes"].astype(str) == G).all(); tl = list(TF); Z = np.abs(np.nan_to_num(M8["Z"])); ix = sorted((tl.index(t) for t in CH), key=lambda i: TF[i])
def prom(t):  # per gene the largest signal of a summit within 1 kb of its start; signal / sample median, mean over samples
    S = [peaks(GA_[t][1], GA_[t][2])] if t in GA_ else [peaks(f, "bed" if "exo" in f else "narrow") for f in GB_[t][0]]; a = np.zeros(len(G))
    for c, p, v in S:
        v = v / np.median(v); b = np.zeros(len(G))
        for ch in np.unique(c):
            q = np.flatnonzero(c == ch); q = q[np.argsort(p[q], kind="stable")]; m = np.flatnonzero(GCH[:len(G)] == ch); lo, hi = np.searchsorted(p[q], GTS[m] - 1000), np.searchsorted(p[q], GTS[m] + 1000, "right")
            for j, x, y in zip(m, lo, hi):
                if y > x: b[j] = v[q[x:y]].max()
        a += b / len(S)
    return a
M = {k: np.zeros_like(OK) for k in ("ChIP-seq ABC", "Binding-BC", "Old ABC", "ChIP-seq promoter peak, top 200", "All genes with a ChIP-seq promoter peak")}; np_ = {}
for i in ix:
    t = TF[i]; M["ChIP-seq ABC"][i] = (CH[t] > 0) & OK[i]; M["Binding-BC"][i] = L0[i]; M["Old ABC"][i] = B0[i]; a = np.where(OK[i], prom(t), 0); k = np.flatnonzero(a > 0); np_[t] = len(k); M["All genes with a ChIP-seq promoter peak"][i][k] = True; M["ChIP-seq promoter peak, top 200"][i][k[np.argsort(-a[k], kind="stable")[:200]]] = True
np.savez_compressed(f"{O}/chip_promoter_sets.npz", tfs=TF, top200=M["ChIP-seq promoter peak, top 200"], any_peak=M["All genes with a ChIP-seq promoter peak"])
def run(S, ex, seed):  # S linked genes; random genes from OK and not ex
    rng = np.random.default_rng(seed); P, rows, B = {k: [] for k in "x p s zx zp zs".split()}, [], {}
    for i in ix:
        l, u = np.flatnonzero(S[i]), np.flatnonzero(OK[i] & ~ex[i]); n = len(l)
        if n < 2: continue
        pi = u[np.argpartition(rng.random((ND, len(u))), n - 1, axis=1)[:, :n]] if n < len(u) else u[rng.integers(0, len(u), (ND, n))]; e = np.r_[l, u]; b = pd.qcut(pd.Series(C[i, e]).rank(method="first"), 20, labels=False).values; pa = []
        for k in range(20):
            nk = int((b[:n] == k).sum()); qk = u[b[n:] == k]
            if nk: qk = qk if len(qk) else u; pa.append(qk[np.argpartition(rng.random((ND, len(qk))), nk - 1, axis=1)[:, :nk]] if nk < len(qk) else qk[rng.integers(0, len(qk), (ND, nk))])
        si = np.concatenate(pa, 1); x = F[i, l]; c, d = cv(F[i, pi], 1), cv(F[i, si], 1); [P[k].append(v) for k, v in zip("x p s zx zp zs".split(), (x, F[i, pi], F[i, si], Z[i, l] >= 2.5, Z[i, pi] >= 2.5, Z[i, si] >= 2.5))]; B[TF[i]] = (x, F[i, pi[0]])
        rows.append(dict(TF=TF[i], n=n, CV=cv(x), random_CV=c.mean(), random_low=np.percentile(c, 2.5), random_high=np.percentile(c, 97.5), same_expression_CV=d.mean(), same_low=np.percentile(d, 2.5), same_high=np.percentile(d, 97.5), z25_pct=100 * (Z[i, l] >= 2.5).mean(), random_z25_pct=100 * (Z[i, pi] >= 2.5).mean(), same_z25_pct=100 * (Z[i, si] >= 2.5).mean()))
    P = {k: np.concatenate(v, 0 if v[0].ndim == 1 else 1) for k, v in P.items()}; x = P["x"]; ds = lambda v: dict(n=len(v), mean=v.mean(), SD=v.std(ddof=1), CV=cv(v), **{f"p{p}": w for p, w in zip(PT, np.percentile(v, PT))}); R_ = [dict(genes="linked", **ds(x), z25_pct=100 * P["zx"].mean())]
    for k, n in (("p", "random"), ("s", "random, same expression")): c = cv(P[k], 1); q = 100 * P["z" + k].mean(1); R_.append(dict(genes=n, **ds(P[k][0]), z25_pct=q.mean(), CV_mean=c.mean(), CV_low=np.percentile(c, 2.5), CV_high=np.percentile(c, 97.5), draws_at_or_above=int((c >= cv(x)).sum()), z25_low=np.percentile(q, 2.5), z25_high=np.percentile(q, 97.5)))
    return pd.DataFrame(R_), pd.DataFrame(rows), x, P["p"][0], B
POOL, PER, V = [], {}, {}
for j, (k, S) in enumerate(M.items()): r, t, x, y, B = run(S, M["All genes with a ChIP-seq promoter peak"] if "promoter" in k else S, 20261221 + j); POOL.append(r.assign(group=k)); PER[k] = t.set_index("TF"); V[k] = (x, y, B)
POOL = pd.concat(POOL); POOL = POOL[["group"] + [c for c in POOL if c != "group"]]; print("@@POOLED"); print(POOL.round(4).to_csv(sep="|", index=False)); print("promoter peak genes per TF:", np_)
for k, t in PER.items(): print("@@COUNT", k, len(t), "TFs | above plain random:", ", ".join(t.index[t.CV > t.random_high]), "| below:", ", ".join(t.index[t.CV < t.random_low]), "| above same expression:", ", ".join(t.index[t.CV > t.same_high]), "| below:", ", ".join(t.index[t.CV < t.same_low]))
a, b, p = PER["ChIP-seq ABC"], PER["Binding-BC"], PER["ChIP-seq promoter peak, top 200"]; a, b = a, b.reindex(a.index); p0 = p; p = p.reindex(a.index); print("@@PER_TF  TF|ChIP n|ChIP CV|random CV (range)|same expression (range)|Binding-BC CV|promoter n|promoter CV|its random (range)|its same expression (range)")
for t in a.index: q, w = a.loc[t], p.loc[t]; print(f"{t}|{q.n:.0f}|{q.CV:.3f}|{q.random_CV:.3f} ({q.random_low:.3f}-{q.random_high:.3f})|{q.same_expression_CV:.3f} ({q.same_low:.3f}-{q.same_high:.3f})|{b.CV.get(t, np.nan):.3f}|{w.n:.0f}|{w.CV:.3f}|{w.random_CV:.3f} ({w.random_low:.3f}-{w.random_high:.3f})|{w.same_expression_CV:.3f} ({w.same_low:.3f}-{w.same_high:.3f})")
print("@@Z25  TF|ChIP ABC %|same expression %|Binding-BC %|promoter genes|promoter %|its same expression %"); [print(f"{t}|{a.z25_pct[t]:.1f}|{a.same_z25_pct[t]:.1f}|{b.z25_pct[t]:.1f}|{p.n[t]:.0f}|{p.z25_pct[t]:.1f}|{p.same_z25_pct[t]:.1f}") for t in a.index]; p = p0
with pd.ExcelWriter(f"{O}/chip_positive_control.xlsx", engine="openpyxl") as w:
    POOL.round(5).to_excel(w, sheet_name="pooled", index=False); [t.round(5).to_excel(w, sheet_name=n) for t, n in zip(PER.values(), ("ChIP_ABC", "Binding_BC", "old_ABC", "ChIP_promoter_top200", "ChIP_promoter_all"))]
tk = [.5, .71, 1, 1.41, 2]; lab = "Fold change after knockdown\n(knockdown / control)"; KS = [("ChIP-seq ABC", "ChIP-seq\nABC", GN), ("Binding-BC", "Binding-BC", OR), ("Old ABC", "Old ABC", "#5E5E5E"), ("ChIP-seq promoter peak, top 200", "ChIP-seq\npromoter peak", "#8FC3AA")]
f, ax = plt.subplots(figsize=(8.2, 4.6)); ps, cs, vs, tx = [], [], [], []
for j, (k, n, c) in enumerate(KS): x, y, _ = V[k]; ps += [2.5 * j, 2.5 * j + 1]; cs += [c, "#D0D0D0"]; vs += [x, y]; tx += [f"{n}\nCV = {cv(x):.3f}", f"Random\ngenes\nCV = {cv(y):.3f}" if "\n" in n else f"Random\nCV = {cv(y):.3f}"]
bx(ax, vs, ps, .62, cs, lw=1.2); ax.set_yscale("log", base=2); ax.set_ylim(.5, 2); logax(ax.yaxis, .5, 2, tk); ax.set_xticks(ps, tx, fontsize=10); ax.set_ylabel(lab, fontsize=12); ax.tick_params(axis="y", labelsize=11); f.tight_layout(); f.savefig(f"{PL}/chip_boxes_pooled.png", dpi=300); plt.close(f)
T_ = sorted(a.index, key=lambda t: -a.CV[t]); y = np.arange(len(T_)); f, ax = plt.subplots(figsize=(4.6, 7)); E = [np.array([np.nan])] * 2
for o, (v, c) in zip((-.27, 0, .27), (([V["ChIP-seq ABC"][2][t][0] for t in T_], GN), ([V["Binding-BC"][2].get(t, E)[0] for t in T_], OR), ([V["ChIP-seq ABC"][2][t][1] for t in T_], "#D0D0D0"))): bx(ax, v, y + o, .23, [c] * len(T_), False, .7)
ax.set_xscale("log", base=2); ax.set_xlim(.5, 2); logax(ax.xaxis, .5, 2, tk); ax.set_yticks(y, T_, fontsize=9.5); ax.set_ylim(len(T_) - .4, -.6); ax.tick_params(axis="y", length=0); ax.set_xlabel("Fold change after knockdown (knockdown / control)", fontsize=10.5); f.legend([matplotlib.patches.Patch(color=c) for c in (GN, OR, "#D0D0D0")], ["ChIP-seq ABC", "Binding-BC", "Random genes"], frameon=False, ncol=3, loc="upper center", fontsize=9.5, columnspacing=1); f.subplots_adjust(left=.18, right=.96, top=.945, bottom=.08); f.savefig(f"{PL}/chip_boxes_per_tf.png", dpi=300); plt.close(f)
f, AX = plt.subplots(1, 2, figsize=(7.4, 4.2), sharex=True, sharey=True); mx = max(a.CV.max(), a.random_high.max(), p.CV.max(), p.random_high.max()) * 1.05; mn = min(a.CV.min(), a.random_low.min(), p.CV.min(), p.random_low.min()) * .93
for ax, t, n, c in ((AX[0], a, "ChIP-seq ABC", GN), (AX[1], p, "ChIP-seq promoter peak", "#5FA385")):
    ax.plot([mn, mx], [mn, mx], color="black", lw=.8, ls=(0, (3, 3))); ax.errorbar(t.random_CV, t.CV, xerr=[t.random_CV - t.random_low, t.random_high - t.random_CV], fmt="o", ms=5.5, color=c, ecolor="#BDBDBD", elinewidth=1, mew=0); ax.set_title(n, fontsize=12); ax.set_xlabel("CV, random genes", fontsize=12); ax.tick_params(labelsize=10.5); ax.set_xlim(mn, mx); ax.set_ylim(mn, mx)
    out = t[(t.CV > t.random_high) | (t.CV < t.random_low)]; OFF = {("ChIP-seq ABC", "ZNF777"): (-4, 16), ("ChIP-seq ABC", "ZIC2"): (-16, 16), ("ChIP-seq ABC", "ZNF282"): (16, -24), ("ChIP-seq promoter peak", "FOXK1"): (-16, 26), ("ChIP-seq promoter peak", "CTCF"): (-16, 42), ("ChIP-seq promoter peak", "ZNF143"): (-8, 54)}; [ax.annotate(q, (w.random_CV, w.CV), xytext=OFF.get((n, q), (6, 5)), textcoords="offset points", fontsize=8.5, arrowprops=dict(arrowstyle="-", lw=.5, color="#777777", shrinkA=0, shrinkB=3) if (n, q) in OFF else None) for q, w in out.iterrows()]
AX[0].set_ylabel("CV, linked genes", fontsize=12); f.tight_layout(); f.savefig(f"{PL}/chip_cv_per_tf.png", dpi=300); print("done")
