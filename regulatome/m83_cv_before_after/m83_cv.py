# m83 (SPEC.md): CV before / after knockdown, linked vs random genes. Arguments: output name, then one link setting per argument as label=source
# (source: current | topn:<version> = same list size as current | tfabc:<version>:<read floor index> | dn:<version>:<rule index or stage1>).
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m83_cv_before_after"; ND = 1000; NAME, SETS = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]; os.makedirs(f"{B}/plots", exist_ok=True)
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS, UG, OK, SET = M8["tfs"].astype(str), M8["genes"].astype(str), M8["OK"], M8["tf_set"].astype(str); E = np.load(f"{B}/out/means_all_cells.npz", allow_pickle=True); K, C = E["kd"], E["control"]; NT = len(TFS); BROAD = np.isin(TFS, ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"])
OK = OK & ((K + C) > 0); FC = (K + .1) / (C + .1); LF = np.log2(FC); MS = ("CV of fold change", "SD of log2 fold change", "CV before", "CV after"); cv = lambda x: x.std(ddof=1) / x.mean()
def links(s):
    if s == "current": return M8["links"] & OK
    if s.startswith(("topn:", "dntopn:")):  # dntopn:best = the denoised version picked by the m81 rule
        w, v = s.split(":", 1); D = np.load(f"{R}/m81_tf_abc/out/tf_abc{'_dn' if w == 'dntopn' else ''}.npz", allow_pickle=True); v = str(np.load(f"{R}/m81_tf_abc/out/eval_dn.npz", allow_pickle=True)["best"]) if v == "best" else v; print(s, "->", v); p = list(D["tfs"].astype(str)); S = np.where(OK, D[f"{v}|S"][[p.index(t) for t in TFS]], -1); n = (M8["links"] & OK).sum(1); M = np.zeros_like(OK)
        for i in range(NT): M[i, np.argsort(-S[i], kind="stable")[:n[i]]] = True
        return M & (S > 0)
    k, v, b = s.split(":"); D = np.load(f"{R}/m81_tf_abc/out/tf_abc{'_dn' if k == 'dn' else ''}.npz", allow_pickle=True); p = list(D["tfs"].astype(str)); ix = [p.index(t) for t in TFS]; M = D[f"{v}|LS"][:, 1, 0 if b == "stage1" else int(b)]; return ((M | D["W10"]) if b == "stage1" else M)[ix] & OK
st = lambda i, g: (cv(FC[i, g]), LF[i, g].std(ddof=1), cv(C[i, g]), cv(K[i, g]))
def one(a):
    i, l = a; l = np.flatnonzero(l); nl = np.setdiff1d(np.flatnonzero(OK[i]), l); rng = np.random.default_rng(20261214 + i); n = min(len(l), len(nl)); cut = n < len(l); A = np.full((ND, 2, 4), np.nan); GS = []
    if n < 10: return None
    L0 = st(i, l)
    for r in range(ND):  # draw, side (linked, random), measure
        g = rng.choice(nl, n, replace=False); GS.append(g); A[r, 0] = st(i, rng.choice(l, n, replace=False)) if cut else L0; A[r, 1] = st(i, g)
    g1 = GS[int(np.argmin(np.abs(A[:, 1, 0] - np.median(A[:, 1, 0]))))]; return A, g1, n, np.median(C[i, l]), np.median(C[i, nl])
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); OR, GY = "#D98C1F", "#9A9A9A"
def save(f, nm, mode): [f.savefig(f"{B}/plots/{nm}_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
def figs(tag, L, T, G1):
    q = T[~T.flag_over_half]; h = T[T.set == "heldout"]; near = lambda x: x.assign(k=(x[MS[0] + " L / R"] - x[MS[0] + " L / R"].median()).abs()).sort_values(["k", "TF"]).TF; a = near(T[T.TF != "NRF1"]).iloc[0]; b = next(t for t in near(h) if t not in ("NRF1", a)); EX = ["NRF1", a, b]
    for mode, (w, hh, fs, ms) in {"slide": (11, 7, 16, 5), "paper": (3.6, 2.4, 6, .9)}.items():
        f, ax = plt.subplots(2, 3, figsize=(w, hh), sharex=True, sharey=True); z = fs / 16
        for c, t in enumerate(EX):
            i = list(TFS).index(t)
            for r, (g, co, nm) in enumerate(((np.flatnonzero(L[i]), OR, "Linked genes"), (G1[t], GY, "Random genes"))):
                x = ax[r, c]; x.plot([.01, 300], [.01, 300], color="#444444", lw=.9 * z, zorder=1); x.scatter(np.maximum(C[i, g], .01), np.maximum(K[i, g], .01), s=ms, c=co, lw=0, alpha=.6, rasterized=True, zorder=2); x.set_xscale("log"); x.set_yscale("log"); x.set_xlim(.01, 300); x.set_ylim(.01, 300); x.set_xticks([.01, 1, 100]); x.set_yticks([.01, 1, 100]); x.minorticks_off(); x.tick_params(labelsize=fs * .85, width=.8 * z, length=4 * z); [s.set_linewidth(.8 * z) for s in x.spines.values()]
                x.text(.05, .95, f"CV {cv(FC[i, g]):.3f}", transform=x.transAxes, fontsize=fs, va="top")
                if r == 0: x.set_title(t, fontsize=fs * 1.1)
                if c == 0: x.set_ylabel(nm + "\nafter (CP10k)", fontsize=fs)
                if r == 1: x.set_xlabel("Before (CP10k)", fontsize=fs)
        f.tight_layout(); save(f, f"before_after_scatter_{tag}", mode)
    for mode, (w, hh, fs, ms) in {"slide": (6.4, 6.4, 18, 70), "paper": (2.3, 2.3, 7, 9)}.items():
        f, x = plt.subplots(figsize=(w, hh)); z = fs / 18; v = T[[MS[0] + " L", MS[0] + " R"]].values; lo, hi = np.nanmin(v) * .9, np.nanmax(v) * 1.1; x.plot([lo, hi], [lo, hi], color="#444444", lw=.9 * z); x.scatter(T[MS[0] + " R"], T[MS[0] + " L"], s=ms, c=OR, edgecolors="white", linewidths=.6 * z, zorder=3); x.set_xscale("log"); x.set_yscale("log"); x.set_xlim(lo, hi); x.set_ylim(lo, hi); tk = [t for t in (.01, .02, .03, .05, .1, .2, .3, .5, 1) if lo < t < hi]; x.minorticks_off(); x.set_xticks(tk, [f"{t:g}" for t in tk]); x.set_yticks(tk, [f"{t:g}" for t in tk]); x.set_aspect("equal"); x.set_xlabel("CV of fold change, random genes", fontsize=fs); x.set_ylabel("CV of fold change, linked genes", fontsize=fs); x.tick_params(labelsize=fs * .85, width=.8 * z, length=4 * z); [s.set_linewidth(.8 * z) for s in x.spines.values()]; f.tight_layout(); save(f, f"cv_per_tf_{tag}", mode)
    return EX
if __name__ == "__main__":
    PO, PT, EXA = [], [], []
    for lab, src in SETS:
        L = links(src)
        with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: RS = p.map(one, [(i, L[i]) for i in range(NT)], chunksize=1)
        rows, G1 = [], {}; AA = np.full((NT, ND, 2, 4), np.nan)
        for i, t in enumerate(TFS):
            r = dict(setting=lab, TF=t, set=SET[i], broad=bool(BROAD[i]), linked=int(L[i].sum()), tested=int(OK[i].sum()), flag_over_half=bool(L[i].sum() > OK[i].sum() / 2))
            if RS[i] is None: PT.append(r); continue
            A, G1[t], r["n_random"], r["control CP10k L"], r["control CP10k not linked"] = RS[i]; AA[i] = A
            for m, mn in enumerate(MS): x, y = A[:, 0, m], A[:, 1, m]; r[f"{mn} L"] = st(i, np.flatnonzero(L[i]))[m]; r[f"{mn} R"] = np.median(y); r[f"{mn} R lo"], r[f"{mn} R hi"] = np.percentile(y, [2.5, 97.5]); r[f"{mn} L / R"] = np.median(x) / np.median(y); r[f"{mn} p"] = (1 + (y >= x).sum()) / (ND + 1)
            rows.append(r); PT.append(r)
        T = pd.DataFrame(rows); ti = np.array([list(TFS).index(t) for t in T.TF]); GR = {"all with links": np.ones(len(T), bool), "development": T.set.values == "development", "held out": T.set.values == "heldout", "broad": T.broad.values, "not broad": ~T.broad.values, "without TFs linked to over half": ~T.flag_over_half.values}
        for gn, g in GR.items():
            for m, mn in enumerate(MS):
                if g.sum() < 2: continue
                x, y = AA[ti[g]][:, :, 0, m], AA[ti[g]][:, :, 1, m]; lr = np.median(np.log(np.median(x, 1) / np.median(y, 1))); nu = np.median(np.log(y / np.median(y, 1, keepdims=True)), 0); yd = np.median(y, 0)
                PO.append(dict(setting=lab, TFs=gn, n_TFs=int(g.sum()), measure=mn, linked=np.median(np.median(x, 1)), random=np.median(yd), random_lo=np.percentile(yd, 2.5), random_hi=np.percentile(yd, 97.5), ratio_median_TF=np.exp(lr), p=(1 + (nu >= lr).sum()) / (ND + 1), p_lower=(1 + (nu <= lr).sum()) / (ND + 1), TFs_linked_above=int((np.median(x, 1) > np.median(y, 1)).sum()), control_CP10k_linked=T["control CP10k L"][g].median(), control_CP10k_not_linked=T["control CP10k not linked"][g].median()))
        EX = figs(f"{NAME}_{src.replace(':', '_').replace(' ', '_')}", L, T, G1); EXA.append(T[T.TF.isin(EX)]); print(lab, "example TFs", EX, flush=True)
    PO, PT = pd.DataFrame(PO), pd.DataFrame(PT); pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 500)
    with pd.ExcelWriter(f"{B}/out/cv_before_after_{NAME}.xlsx") as w: PO.to_excel(w, sheet_name="pooled", index=False); PT.to_excel(w, sheet_name="per_TF", index=False)
    print(PO.round(4).to_string(index=False)); print(pd.concat(EXA).round(4).T.to_string()); print(PT[["setting", "TF", "set", "n_random"] + [f"{MS[0]} {q}" for q in ("L", "R", "R lo", "R hi", "p")] + [f"{MS[1]} {q}" for q in ("L", "R", "p")] + [f"{m} {q}" for m in MS[2:] for q in ("L", "R")]].dropna().round(4).to_string(index=False)); print("done")
