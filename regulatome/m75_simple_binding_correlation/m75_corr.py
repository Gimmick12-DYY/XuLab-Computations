# m75 (SPEC.md): Spearman correlation of raw reads near the TSS with Perturb-seq z, TF swap, bootstrap, split-half ceiling, binned means. Report only.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon, binomtest, spearmanr
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m75_simple_binding_correlation/out"; NB = NS = 200
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); C = np.load(f"{O}/binding_counts.npz", allow_pickle=True); HR = np.load(f"{O}/response_halves.npz", allow_pickle=True)
TFS = F["tfs"].astype(str); SET = F["tf_set"].astype(str); OK = F["OK"]; Z = np.nan_to_num(F["Z"]); LINKS = ((F["FA"][:, :, 0] > 0) & OK).sum(1); NT = len(TFS); X = C["X"].astype(float); AT = C["ATAC"].astype(float); READS = C["reads"]; assert list(C["tfs"]) == list(F["tfs"]) == list(HR["tfs"])
WN = ["1 kb", "10 kb", "50 kb"]; YS = {"signed z": Z, "|z|": np.abs(Z)}; GS = ["all genes", "genes with reads"]; ADJ = ["reads", "reads, ATAC-adjusted"]
BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]
pc = lambda a, q: np.percentile(a, q) if len(a) else np.nan
def cc(a, b): return np.nan if np.ptp(a) == 0 or np.ptp(b) == 0 else np.corrcoef(a, b)[0, 1]
def sp(x, y, a=None):
    if len(x) < 3: return np.nan
    x, y = rankdata(x), rankdata(y); r = cc(x, y)
    if a is None or not np.isfinite(r): return r
    a = rankdata(a); u, v = cc(x, a), cc(y, a); return (r - u * v) / np.sqrt((1 - u * u) * (1 - v * v))
def genes(i, w, gs): return np.flatnonzero(OK[i] & ((X[i, w] > 0) if gs != "all genes" else True))
def task(i):
    rng = np.random.default_rng(20261211 + i); draws = rng.choice(np.array([j for j in range(NT) if j != i]), NS); out = []
    for w in range(3):
        for gs in GS:
            g = genes(i, w, gs); n = len(g)
            if n < 20: continue
            x = X[i, w, g]; B = [rng.integers(0, n, n) for _ in range(NB)]
            for ad in ADJ:
                a = AT[w, g] if ad != "reads" else None; f = lambda k, y: sp(x[k], y[k], None if a is None else a[k]); al = np.arange(n)
                for yn, Y in YS.items():
                    y = Y[i, g]; r = f(al, y); bs = np.array([f(b, y) for b in B]); bs = bs[np.isfinite(bs)]; sw = np.array([f(np.flatnonzero(OK[j, g]), Y[j, g]) for j in draws])
                    out.append(dict(i=i, window=WN[w], score=ad, gene_set=gs, y=yn, n=n, rho=r, lo=pc(bs, 2.5), hi=pc(bs, 97.5), swap=sw))
    return out
def halfcorr(A, B, m):  # per split: Spearman TF i half 1 vs TF j half 2; A, B: split x TF x gene; returns own and cross means
    own = np.zeros((A.shape[0], NT)); cr = np.zeros((A.shape[0], NT))
    for s in range(A.shape[0]):
        a = np.stack([rankdata(v) for v in A[s][:, m]]); b = np.stack([rankdata(v) for v in B[s][:, m]]); a -= a.mean(1, keepdims=True); b -= b.mean(1, keepdims=True); a /= np.sqrt((a ** 2).sum(1, keepdims=True)); b /= np.sqrt((b ** 2).sum(1, keepdims=True))
        M = a @ b.T; own[s] = np.diag(M); cr[s] = (M.sum(1) - np.diag(M)) / (NT - 1)
    return own.mean(0), cr.mean(0)
sb = lambda r: 2 * r / (1 + r)
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: RES = [r for rr in p.map(task, range(NT), chunksize=1) for r in rr]
    # ceiling, on genes tested in every TF (own genes of the TFs left out)
    m = OK.all(0); print("genes used for split halves", int(m.sum()), flush=True); H = HR["H"]; H1 = C["H1"]; CE = []
    rr = {yn: halfcorr(f(H[0]), f(H[1]), m) for yn, f in (("signed z", lambda v: v), ("|z|", np.abs))}
    bb = {w: halfcorr(H1[:, :, k].transpose(1, 0, 2).astype(float), (X[None, :, k] - H1[:, :, k].transpose(1, 0, 2)).astype(float), m) for k, w in enumerate(WN)}
    for i, t in enumerate(TFS):
        for w in WN:
            for yn in YS:
                r, rc = rr[yn][0][i], rr[yn][1][i]; b, bc = bb[w][0][i], bb[w][1][i]
                CE.append(dict(TF=t, window=w, y=yn, knockdown_cells=int(HR["cells"][i]), binding_cells=int(C["cells"][i]), reads=int(READS[i]), response_split_half=r, response_SB=sb(r), response_half_vs_other_TFs=rc, binding_split_half=b, binding_SB=sb(b), binding_half_vs_other_TFs=bc, ceiling=np.sqrt(max(sb(r), 0) * max(sb(b), 0))))
    CE = pd.DataFrame(CE); cd = CE.set_index(["TF", "window", "y"]).ceiling
    rows, SW = [], {}
    for r in RES:
        t = TFS[r["i"]]; s = r["swap"]; v = s[np.isfinite(s)]; mu = v.mean() if len(v) else np.nan
        rows.append(dict(TF=t, set=SET[r["i"]], broad=t in BROAD, links=int(LINKS[r["i"]]), reads=int(READS[r["i"]]), window=r["window"], score=r["score"], gene_set=r["gene_set"], y=r["y"], n_genes=r["n"], rho=r["rho"], boot_lo=r["lo"], boot_hi=r["hi"], swap_mean=mu, swap_lo=pc(v, 2.5), swap_hi=pc(v, 97.5),
                         swap_p=(1 + np.sum(np.abs(v - mu) >= abs(r["rho"] - mu))) / (1 + len(v)) if len(v) and np.isfinite(r["rho"]) else np.nan, ceiling=cd[(t, r["window"], r["y"])] if r["gene_set"] == "all genes" and r["score"] == "reads" else np.nan)); SW[(t, r["window"], r["score"], r["gene_set"], r["y"])] = s
    P = pd.DataFrame(rows); PO = []
    for (w, sc, gs, yn), d in P.groupby(["window", "score", "gene_set", "y"], sort=False):
        d = d.dropna(subset=["rho"])
        for grp, dd in {"all 63": d, "56 with links": d[d.links > 0], "broad 8": d[d.broad]}.items():
            q = dd.rho.values; S = np.array([SW[(t, w, sc, gs, yn)] for t in dd.TF]); md = np.nanmedian(S, 0); md = md[np.isfinite(md)]; mu = md.mean(); npos = int((q > 0).sum())
            PO.append(dict(source="m75 simple", window=w, score=sc, gene_set=gs, y=yn, group=grp, TFs=len(q), median_rho=np.median(q), TFs_rho_pos=npos, sign_p=binomtest(npos, int((q != 0).sum())).pvalue, wilcoxon_p=wilcoxon(q)[1], swap_median_mean=mu, swap_median_lo=pc(md, 2.5), swap_median_hi=pc(md, 97.5), swap_median_p=(1 + np.sum(np.abs(md - mu) >= abs(np.median(q) - mu))) / (1 + len(md)),
                           TFs_swap_p_lt_05=int((dd.swap_p < .05).sum()), rho_vs_reads_spearman=spearmanr(dd.rho, dd.reads)[0], median_ceiling=dd.ceiling.median()))
    M4 = pd.read_excel(f"{R}/m74_binding_response_correlation/out/binding_response_correlation.xlsx", sheet_name="pooled"); M4 = M4[M4.score.isin(["1 ABC sum", "2 peak signal"]) & (M4.gene_set == "all genes")]
    for r in M4.itertuples(): PO.append(dict(source="m74", window="", score=r.score[2:], gene_set=r.gene_set, y=r.y, group={"all TFs": "56 with links", "broad TFs": "broad 8"}[r.group], TFs=r.TFs, median_rho=r.median_rho, TFs_rho_pos=r.TFs_rho_pos, sign_p=r.sign_p, wilcoxon_p=r.wilcoxon_p, swap_median_mean=r.swap_median_mean, swap_median_lo=r.swap_median_lo, swap_median_hi=r.swap_median_hi, swap_median_p=r.swap_median_p, rho_vs_reads_spearman=r.rho_vs_fragments_spearman))
    PO = pd.DataFrame(PO)
    # binned
    c = P[(P.window == "10 kb") & (P.score == "reads") & (P.gene_set == "all genes") & (P.y == "signed z") & ~P.TF.isin(["NRF1", "CTCF"])].copy(); c["gap"] = (c.rho - c.swap_mean).abs(); top = list(c.sort_values("gap", ascending=False).TF[:2]); BN = []
    for t in ["NRF1", "CTCF"] + top:
        i = list(TFS).index(t); g = genes(i, 1, "all genes"); x = X[i, 1, g]; b = np.zeros(len(g), int); nz = np.flatnonzero(x > 0); o = nz[np.lexsort((np.random.default_rng(20261214).random(len(nz)), x[nz]))]
        for k, ix in enumerate(np.array_split(o, 19)): b[ix] = k + 1
        for yn, Y in YS.items():
            for k in range(20):
                q = np.flatnonzero(b == k)
                if not len(q): continue
                y = Y[i, g[q]]; se = y.std(ddof=1) / np.sqrt(len(y)) if len(y) > 1 else np.nan; ot = np.array([Y[j, g[q]][OK[j, g[q]]].mean() for j in range(NT) if j != i])
                BN.append(dict(TF=t, y=yn, bin=k + 1, n=len(q), reads_min=x[q].min(), reads_max=x[q].max(), reads_median=np.median(x[q]), CPM_median=np.median(x[q]) / READS[i] * 1e6, mean_y=y.mean(), lo=y.mean() - 1.96 * se, hi=y.mean() + 1.96 * se, other_TFs_mean=ot.mean(), other_TFs_lo=np.percentile(ot, 2.5), other_TFs_hi=np.percentile(ot, 97.5)))
    BN = pd.DataFrame(BN); SWT = pd.DataFrame([dict(zip(["TF", "window", "score", "gene_set", "y"], k), **{"draw": d + 1, "swap_rho": v}) for k, a in SW.items() for d, v in enumerate(a)])
    notes = pd.DataFrame({"note": ["m75 (SPEC.md). x = HITAG read 5-prime ends within the window of the TSS; no peaks, no ABC, no link rule. CPM has the same ranks as counts, so the same rho.", "ATAC-adjusted: partial Spearman given OmniATAC ends in the same window.", "swap: the TF's scores against another TF's z, 200 draws (same draws as m74); bootstrap 200 resamples over genes.",
        "ceiling = sqrt(Spearman-Brown response reliability x Spearman-Brown binding reliability); negative reliability = 0. 20 random splits; NTC cells split too.", "half_vs_other_TFs: half 1 of the TF against half 2 of each other TF (what is shared by all TFs).", "split halves use the genes tested in all 63 TFs.", "binned: +-10 kb, bin 1 = genes with no read, bins 2-20 equal size; other_TFs = mean of the other 62 TFs' z in the same bins, with the 2.5-97.5 % range over TFs.", "m74 rows: 56 TFs with Stage 1 links; compare with the '56 with links' group."]})
    with pd.ExcelWriter(f"{O}/simple_binding_correlation.xlsx") as w:
        for n, d in dict(pooled=PO, per_TF=P, ceiling=CE, swap=SWT, binned=BN, notes=notes).items(): d.to_excel(w, n, index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    print(PO.round(4).to_string(index=False)); print(CE.groupby(["window", "y"], sort=False)[["response_split_half", "response_SB", "response_half_vs_other_TFs", "binding_split_half", "binding_SB", "binding_half_vs_other_TFs", "ceiling"]].median().round(3).to_string()); print(top); print("done")
