# m84 (SPEC.md, "Imputed binding as the binding input"), step 1: elements, gene lists and ChIP-seq overlap from the imputed calls; versions unmasked, ATAC_mask, accessibility_mask, and the raw reads as a check.
b_ = open("/work/users/d/y/dyy12/XuLab/regulatome/m84_redo/m84_chip_sites_build.py").read(); exec(b_[:b_.index("def listP(")]); import scipy.sparse as sp; from scipy.io import mmread; from scipy.stats import poisson
OI = f"{R}/m84_redo/out/imputed_binding"; os.makedirs(OI, exist_ok=True); UW = "/work/users/d/y/dyy12/XuLab/unified/work"
VER = {"raw_bins": "mm/matrix.mtx.gz", "unmasked": "impute/matrix_csr.npz.pre_openmask", "ATAC_mask": "impute/matrix_csr.npz", "accessibility_mask": "impute_atac_cpm_drop5/matrix_csr.npz"}
m_ = open(f"{R}/m46_stage1_imputed/m46_masks.py").read(); ns_ = {}; exec(m_[:m_.index("MAP = chrom_ok")], ns_); MAP = ns_["chrom_ok"] & ~ns_["bl"]; BC, BS = ns_["R"].c.values.astype(str), ns_["R"].s.values.astype(np.int64)
def bins_el(idx):  # bins as elements, with the promoter rule of m81 and m85
    c, s, e = BC[idx], BS[idx], BS[idx] + 1000; g, el_, d, h = pairs(c, (s + e) / 2); C = contact(g, d, h); slf = (s[el_] - 250 < TS[g]) & (e[el_] + 250 > TS[g]); pe = np.zeros(len(c), bool)
    for ch in CHS: m = np.flatnonzero(c == ch); x = np.sort(PS[PC == ch]); pe[m] = np.searchsorted(x, e[m], "left") > np.searchsorted(x + 500, s[m], "right")
    return dict(c=c, s=s, e=e, g=g, el=el_, d=np.abs(d), C=C, keep=slf | ~pe[el_])
def listC(E, act, ok, i):
    w = act[E["el"]] * E["C"]; S = np.bincount(E["g"], w, nG); sh = w / np.where(S[E["g"]] > 0, S[E["g"]], 1); k = E["keep"] & (sh >= .02) & ok[E["el"]]; M = np.zeros(nG, bool); M[E["g"][k]] = True; return M & OK[i], int(k.sum())
def both(E, r, n, i, nm, o, q): a = r / n * 1e6; ok = r >= 5; o[f"{nm}|A"] = listA(E, np.where(ok, a, 0), i); o[f"{nm}|C"], q[f"{nm}|links"] = listC(E, a, ok, i); q[f"{nm}|usable_elements"] = int(ok.sum()); q[f"{nm}|genes_all_links"] = int(o[f"{nm}|C"].sum()); q[f"{nm}|genes_strength"] = int(o[f"{nm}|A"].sum())
def top(v, i, n=5000): return np.lexsort((np.random.default_rng([20270000, i]).random(len(v)), -v))[:n]
def job(t):
    i = TFS.index(t); o, q, IV = {}, dict(TF=t), {}; f = f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"; P = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 6, 8, 9]) if os.path.exists(f) and os.path.getsize(f) else pd.DataFrame({k: [] for k in (0, 1, 2, 6, 8, 9)}); P = P[P[8] >= -np.log10(.05)]; c, p = P[0].values.astype(str), (P[1] + P[9]).values.astype(np.int64)
    E = el(c, p); X, n = ends(f"{FR}/TF.{t}.bed.gz"); both(E, cnt(X, E["c"], E["s"], E["e"]), n, i, "raw", o, q); q["raw|signal"] = n; J = P.drop_duplicates([0, 1, 2]); tp = top(J[6].values.astype(float), i); a = (J[0].values.astype(str), J[1].values.astype(np.int64), J[2].values.astype(np.int64)); b = (a[0], (J[1] + J[9]).values.astype(np.int64) // 1000 * 1000); q["raw|sites"] = len(J)
    IV["raw peaks|all"] = a; IV["raw peaks|top 5,000"] = tuple(x[tp] for x in a)
    for l, k in (("all", slice(None)), ("top 5,000", tp)): u = pd.DataFrame(dict(c=b[0][k], s=b[1][k])).drop_duplicates(); IV[f"raw peaks as 1 kb bins|{l}"] = (u.c.values.astype(str), u.s.values.astype(np.int64), u.s.values.astype(np.int64) + 1000)
    cut = None
    for v, f in VER.items():
        if v == "unmasked": cut = None
        f = f"{UW}/{t.lower()}/{f}"
        if not os.path.exists(f): q[f"{v}|missing"] = 1; continue
        m = (mmread(f) if v == "raw_bins" else sp.load_npz(f)).tocsr(); assert m.shape[0] == len(BC) and (m.data > 0).all(); r = np.diff(m.indptr).astype(np.int64); nc = m.shape[1]; del m; n = int(r.sum()); x = r[MAP]
        if v in ("raw_bins", "unmasked"):  # background and cutoff; the masked versions use the cutoff of the unmasked one
            lam = x.mean(); h = np.bincount(x); ge = h[::-1].cumsum()[::-1]; pv = poisson.sf(np.arange(len(h)) - 1, lam); w = np.flatnonzero((pv * len(x) / np.maximum(ge, 1) <= .05) & (ge > 0)); cut = max(5, int(w.min())) if len(w) else len(h); q.update({"cells": nc, f"{v}|background_cells_per_bin": lam, f"{v}|cutoff_cells": cut})
        if cut is None: q[f"{v}|skipped_no_cutoff"] = 1; continue
        s = MAP & (r >= cut); E = bins_el(np.flatnonzero(s | PB)); y = r[s | PB]; both(E, y, n, i, v, o, q); ix = np.flatnonzero(s); tp = ix[top(r[ix], i)]; q[f"{v}|signal"] = n; q[f"{v}|sites"] = len(ix); q[f"{v}|median_cells_in_sites"] = float(np.median(r[ix])) if len(ix) else np.nan; q[f"{v}|calls_in_sites_pct"] = 100 * r[ix].sum() / n
        IV[f"{v}|all"], IV[f"{v}|top 5,000"] = [(BC[k], BS[k], BS[k] + 1000) for k in (ix, tp)]
    print(q, flush=True); return t, o, q, IV if t in CT else None
if __name__ == "__main__":
    setup(); PKS = {t: union(source(t)[0]) for t in CT}; off = {c: np.flatnonzero(BC == c)[0] for c in np.unique(BC)}; PB = np.zeros(len(BC), bool); PB[[off[c] + p // 1000 for c, p in zip(PC, PS + 250)]] = True; PB &= MAP; print("mappable bins", int(MAP.sum()), "bins with a gene start", int(PB.sum()), flush=True); assert (BC[[off["chr1"], off["chrX"]]] == ["chr1", "chrX"]).all()
    with Pool(min(NC, 6)) as p: RS = p.map(job, TFS, chunksize=1)
    ks = [f"{v}|{r}" for v in ["raw"] + list(VER) for r in "AC"]; L_ = {k: np.zeros((len(TFS), nG), bool) for k in ks}
    for t, o, _, _ in RS:
        for k, M in o.items(): L_[k][TFS.index(t)] = M
    for r, d in (("A", "list_rule_A_strength_top1000"), ("C", "list_rule_C_all_links")):
        z = np.load(f"{R}/m84_redo/out/{d}/binding_bc_lists.npz", allow_pickle=True)["M"]; bad = [t for t, a, b in zip(TFS, L_[f"raw|{r}"], z) if (a != b).any()]; print("@@CHECK raw lists, rule", r, "TFs that differ:", bad); assert not bad
    for v in VER: np.savez_compressed(f"{OI}/lists_{v if v == 'raw_bins' else 'imputed_' + v}.npz", tfs=np.array(TFS), genes=np.array(UG).astype(str), A=L_[f"{v}|A"], C=L_[f"{v}|C"])
    pd.DataFrame([x[2] for x in RS]).to_csv(f"{OI}/counts_per_tf.tsv", sep="\t", index=False); IV = {x[0]: x[3] for x in RS if x[3] is not None}; rows = []; fr = lambda a, b: 100 * frac(a, b) if len(a[0]) and len(b[0]) else np.nan
    for k in IV[CT[0]]:
        A = np.array([[fr(IV[t][k], PKS[u]) if k in IV[t] else np.nan for u in CT] for t in CT])
        for j, t in enumerate(CT): m = np.arange(len(CT)) != j; s, l = k.split("|"); rows.append(dict(sites=s, which=l, TF=t, n_sites=len(IV[t][k][0]) if k in IV[t] else 0, chip_peaks=len(PKS[t][0]), in_own_chip_pct=A[j, j], in_other_chip_median_pct=np.nanmedian(A[j, m]), other_TFs_sites_in_this_chip_median_pct=np.nanmedian(A[m, j]), rank_among_19_TFs_sites=1 + int((A[m, j] > A[j, j]).sum()) if np.isfinite(A[j, j]) else np.nan))
    pd.DataFrame(rows).to_csv(f"{OI}/sites_in_chip_peaks.tsv", sep="\t", index=False); print("done")
