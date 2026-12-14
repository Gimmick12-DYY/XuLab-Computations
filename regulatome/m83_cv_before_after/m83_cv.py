# m83 (SPEC.md): CV before / after knockdown, linked vs random genes. Arguments: output name, then one link setting per argument as label=source
# (source: current | tfabc:<version>:<read floor index> | dn:<version>:<rule index or stage1>).
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m83_cv_before_after"; ND = 1000; NAME, SETS = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]; os.makedirs(f"{B}/plots", exist_ok=True)
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TFS, UG, OK, SET = M8["tfs"].astype(str), M8["genes"].astype(str), M8["OK"], M8["tf_set"].astype(str); E = np.load(f"{B}/out/means_all_cells.npz", allow_pickle=True); K, C = E["kd"], E["control"]; NT = len(TFS); BROAD = np.isin(TFS, ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"])
OK = OK & ((K + C) > 0); CV = np.abs(K - C) / np.sqrt(2) / ((K + C) / 2); FC = (K + .1) / (C + .1)
def links(s):
    if s == "current": return M8["links"] & OK
    k, v, b = s.split(":"); D = np.load(f"{R}/m81_tf_abc/out/tf_abc{'_dn' if k == 'dn' else ''}.npz", allow_pickle=True); p = list(D["tfs"].astype(str)); ix = [p.index(t) for t in TFS]; M = D[f"{v}|LS"][:, 1, 0 if b == "stage1" else int(b)]; return ((M | D["W10"]) if b == "stage1" else M)[ix] & OK
st = lambda i, g: (np.median(CV[i, g]), FC[i, g].std(ddof=1) / FC[i, g].mean())
def one(a):
    i, l = a; l = np.flatnonzero(l); nl = np.setdiff1d(np.flatnonzero(OK[i]), l); rng = np.random.default_rng(20261214 + i); n = min(len(l), len(nl)); cut = n < len(l); A = np.full((ND, 2, 2), np.nan)
    if n < 10: return None
    L0 = st(i, l); g1 = None
    for r in range(ND):  # draw, side (linked, random), measure
        g = rng.choice(nl, n, replace=False); g1 = g if r == 0 else g1; A[r, 0] = st(i, rng.choice(l, n, replace=False)) if cut else L0; A[r, 1] = st(i, g)
    return A, g1, n, np.median(C[i, l]), np.median(C[i, nl])
def swap(L):  # median CV of list j in the knockdown of TF i
    M = np.full((NT, NT), np.nan); I = np.flatnonzero(L.sum(1) >= 10)
    for i in I:
        for j in I: M[i, j] = np.median(CV[i, L[j] & OK[i]])
    return M
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); OR, GY = "#D98C1F", "#9A9A9A"
def save(f, nm, mode): [f.savefig(f"{B}/plots/{nm}_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
def figs(tag, L, T, G1):
    q = T[~T.flag_over_half]; h = T[T.set == "heldout"]; near = lambda x: x.assign(k=(x["CV L / R"] - x["CV L / R"].median()).abs()).sort_values(["k", "TF"]).TF; a = near(T[T.TF != "NRF1"]).iloc[0]; b = next(t for t in near(h) if t not in ("NRF1", a)); EX = ["NRF1", a, b]
    for mode, (w, hh, fs, ms) in {"slide": (11, 7, 16, 5), "paper": (3.6, 2.4, 6, .9)}.items():
        f, ax = plt.subplots(2, 3, figsize=(w, hh), sharex=True, sharey=True); z = fs / 16
        for c, t in enumerate(EX):
            i = list(TFS).index(t)
            for r, (g, co, nm) in enumerate(((np.flatnonzero(L[i]), OR, "Linked genes"), (G1[t], GY, "Random genes"))):
                x = ax[r, c]; x.plot([.01, 300], [.01, 300], color="#444444", lw=.9 * z, zorder=1); x.scatter(np.maximum(C[i, g], .01), np.maximum(K[i, g], .01), s=ms, c=co, lw=0, alpha=.6, rasterized=True, zorder=2); x.set_xscale("log"); x.set_yscale("log"); x.set_xlim(.01, 300); x.set_ylim(.01, 300); x.set_xticks([.01, 1, 100]); x.set_yticks([.01, 1, 100]); x.minorticks_off(); x.tick_params(labelsize=fs * .85, width=.8 * z, length=4 * z); [s.set_linewidth(.8 * z) for s in x.spines.values()]
                if r == 0: x.set_title(t, fontsize=fs * 1.1)
                if c == 0: x.set_ylabel(nm + "\nafter (CP10k)", fontsize=fs)
                if r == 1: x.set_xlabel("Before (CP10k)", fontsize=fs)
        f.tight_layout(); save(f, f"before_after_scatter_{tag}", mode)
    for mode, (w, hh, fs, ms) in {"slide": (6.4, 6.4, 18, 70), "paper": (2.3, 2.3, 7, 9)}.items():
        f, x = plt.subplots(figsize=(w, hh)); z = fs / 18; v = T[["CV L", "CV R"]].values; lo, hi = np.nanmin(v) * .9, np.nanmax(v) * 1.1; x.plot([lo, hi], [lo, hi], color="#444444", lw=.9 * z); x.scatter(T["CV R"], T["CV L"], s=ms, c=OR, edgecolors="white", linewidths=.6 * z, zorder=3); x.set_xscale("log"); x.set_yscale("log"); x.set_xlim(lo, hi); x.set_ylim(lo, hi); tk = [t for t in (.01, .02, .03, .05, .1, .2, .3, .5, 1) if lo < t < hi]; x.minorticks_off(); x.set_xticks(tk, [f"{t:g}" for t in tk]); x.set_yticks(tk, [f"{t:g}" for t in tk]); x.set_aspect("equal"); x.set_xlabel("CV, random genes", fontsize=fs); x.set_ylabel("CV, linked genes", fontsize=fs); x.tick_params(labelsize=fs * .85, width=.8 * z, length=4 * z); [s.set_linewidth(.8 * z) for s in x.spines.values()]; f.tight_layout(); save(f, f"cv_per_tf_{tag}", mode)
    return EX
if __name__ == "__main__":
    PO, PT, EXA = [], [], []
    for lab, src in SETS:
        L = links(src)
        with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: RS = p.map(one, [(i, L[i]) for i in range(NT)], chunksize=1)
        W = swap(L); rows, G1 = [], {}; AA = np.full((NT, ND, 2, 2), np.nan); MS = ("CV", "fold-change CV")
        for i, t in enumerate(TFS):
            r = dict(setting=lab, TF=t, set=SET[i], broad=bool(BROAD[i]), linked=int(L[i].sum()), tested=int(OK[i].sum()), flag_over_half=bool(L[i].sum() > OK[i].sum() / 2))
            if RS[i] is None: PT.append(r); continue
            A, G1[t], r["n_random"], r["control CP10k L"], r["control CP10k not linked"] = RS[i]; AA[i] = A
            for m, mn in enumerate(MS): x, y = A[:, 0, m], A[:, 1, m]; r[f"{mn} L"] = st(i, np.flatnonzero(L[i]))[m]; r[f"{mn} R"] = y.mean(); r[f"{mn} R lo"], r[f"{mn} R hi"] = np.percentile(y, [2.5, 97.5]); r[f"{mn} L / R"] = x.mean() / y.mean(); r[f"{mn} p"] = (1 + (y >= x).sum()) / (ND + 1)
            r["CV of other TFs' lists"] = np.nanmean(np.delete(W[i], i)); rows.append(r); PT.append(r)
        T = pd.DataFrame(rows); ti = np.array([list(TFS).index(t) for t in T.TF]); GR = {"all with links": np.ones(len(T), bool), "development": T.set.values == "development", "held out": T.set.values == "heldout", "broad": T.broad.values, "not broad": ~T.broad.values, "without TFs linked to over half": ~T.flag_over_half.values}
        for gn, g in GR.items():
            for m, mn in enumerate(MS):
                if g.sum() < 2: continue
                x, y = AA[ti[g]][:, :, 0, m], AA[ti[g]][:, :, 1, m]; lr = np.median(np.log(x.mean(1) / y.mean(1))); nu = np.median(np.log(y / y.mean(1, keepdims=True)), 0); yd = np.median(y, 0)
                PO.append(dict(setting=lab, TFs=gn, n_TFs=int(g.sum()), measure=mn, linked=np.median(x.mean(1)), random=yd.mean(), random_lo=np.percentile(yd, 2.5), random_hi=np.percentile(yd, 97.5), ratio_median_TF=np.exp(lr), p=(1 + (nu >= lr).sum()) / (ND + 1), p_lower=(1 + (nu <= lr).sum()) / (ND + 1), TFs_linked_above=int((x.mean(1) > y.mean(1)).sum()), control_CP10k_linked=T["control CP10k L"][g].median(), control_CP10k_not_linked=T["control CP10k not linked"][g].median(), other_TFs_lists=T["CV of other TFs' lists"][g].median() if m == 0 else np.nan, TFs_own_above_other_lists=int((T["CV L"][g] > T["CV of other TFs' lists"][g]).sum()) if m == 0 else np.nan))
        EX = figs(f"{NAME}_{src.replace(':', '_').replace(' ', '_')}", L, T, G1); EXA.append(T[T.TF.isin(EX)]); print(lab, "example TFs", EX, flush=True)
    PO, PT = pd.DataFrame(PO), pd.DataFrame(PT); pd.set_option("display.width", 320); pd.set_option("display.max_columns", 80); pd.set_option("display.max_rows", 500)
    with pd.ExcelWriter(f"{B}/out/cv_before_after_{NAME}.xlsx") as w: PO.to_excel(w, sheet_name="pooled", index=False); PT.to_excel(w, sheet_name="per_TF", index=False)
    print(PO.round(4).to_string(index=False)); print(pd.concat(EXA).round(4).T.to_string()); print(PT[["setting", "TF", "linked", "CV L", "CV R", "CV L / R", "CV p", "control CP10k L", "control CP10k not linked"]].round(4).to_string(index=False)); print("done")
