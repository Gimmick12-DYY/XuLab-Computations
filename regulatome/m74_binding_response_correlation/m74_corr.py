# m74 (SPEC.md): Spearman correlation of binding strength with Perturb-seq z, per TF, with bootstrap and TF-swap references. Report only.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import rankdata, wilcoxon, binomtest, spearmanr
from multiprocessing import Pool
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m74_binding_response_correlation"; O = f"{B}/out"; os.makedirs(O, exist_ok=True)
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"; NB = 20 if QUICK else 200; NS = 20 if QUICK else 200
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); G = np.load(f"{R}/m72_chromhmm_direction/out/m72_features.npz", allow_pickle=True); assert list(F["tfs"]) == list(G["tfs"])
TFS = F["tfs"].astype(str); SET = F["tf_set"].astype(str); OK = F["OK"]; Z = np.nan_to_num(F["Z"]); FA = F["FA"]; LINK = (FA[:, :, 0] > 0) & OK; assert int(LINK.sum()) == 183470
NT = len(TFS); an = list(F["abc_names"].astype(str)); fc = list(G["fc_names"].astype(str)); FC = G["FC"]
abc = FA[:, :, an.index("abc_sum")]
SC = {"1 ABC sum": abc, "2 peak signal": FA[:, :, an.index("signal_max")], "3 linked peaks": sum(FC[:, :, fc.index(f"n_peaks_{c}")] for c in "PERO")}
for c in "PERO": SC[f"4 ABC sum {c}"] = abc * FC[:, :, fc.index(f"abc_share_{c}")]
SC["5 signed (P+E-R)"] = SC["4 ABC sum P"] + SC["4 ABC sum E"] - SC["4 ABC sum R"]
for k in SC: SC[k] = np.where(LINK, SC[k], 0.0).astype(float)
YS = {"signed z": Z, "|z|": np.abs(Z)}
BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]
EV = pd.read_csv(f"{R}/m21_tf_tiers/out/tf_evidence_table.tsv", sep="\t").set_index("tf")
def pc(a, q): return np.percentile(a, q) if len(a) else np.nan
def sp(x, y):
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0: return np.nan
    return np.corrcoef(rankdata(x), rankdata(y))[0, 1]
def genes(i, s, gs):
    if gs == "all genes": return OK[i]
    return LINK[i] if s.startswith("5") else (SC[s][i] > 0)
def task(i):
    rng = np.random.default_rng(20261211 + i); others = np.array([j for j in range(NT) if j != i]); draws = rng.choice(others, NS)
    out = []
    for s in SC:
        for gs in ["linked genes", "all genes"]:
            m = genes(i, s, gs); g = np.flatnonzero(m); n = len(g)
            if n < 20: continue
            x = SC[s][i, g]
            for yn, Y in YS.items():
                y = Y[i, g]; r = sp(x, y)
                bs = [sp(x[b], y[b]) for b in (rng.integers(0, n, n) for _ in range(NB))]
                sw = []
                for j in draws:
                    k = OK[j, g]; sw.append(sp(x[k], Y[j, g[k]]) if k.sum() >= 20 else np.nan)
                out.append(dict(i=i, score=s, gene_set=gs, y=yn, n=n, rho=r, lo=pc(np.array(bs)[np.isfinite(bs)], 2.5), hi=pc(np.array(bs)[np.isfinite(bs)], 97.5), swap=np.array(sw)))
    return out
if __name__ == "__main__":
    with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: RES = [r for rr in p.map(task, range(NT)) for r in rr]
    rows = []; SW = {}
    for r in RES:
        sw = r["swap"]; swv = sw[np.isfinite(sw)]; mu = swv.mean() if len(swv) else np.nan; t = TFS[r["i"]]
        pp = (1 + np.sum(np.abs(swv - mu) >= abs(r["rho"] - mu))) / (1 + len(swv)) if np.isfinite(r["rho"]) and len(swv) else np.nan
        rows.append(dict(TF=t, set=SET[r["i"]], broad=t in BROAD, links=int(LINK[r["i"]].sum()), fragments=EV.fragments.get(t, np.nan), cells=EV.cells.get(t, np.nan), score=r["score"], gene_set=r["gene_set"], y=r["y"], n_genes=r["n"],
                         rho=r["rho"], boot_lo=r["lo"], boot_hi=r["hi"], swap_mean=mu, swap_lo=pc(swv, 2.5), swap_hi=pc(swv, 97.5), swap_p=pp))
        SW[(t, r["score"], r["gene_set"], r["y"])] = sw
    P = pd.DataFrame(rows)
    # pooled
    PO = []
    for (s, gs, yn), d in P.groupby(["score", "gene_set", "y"], sort=False):
        for grp, dd in {"all TFs": d, "broad TFs": d[d.broad]}.items():
            rr = dd.rho.dropna().values
            if len(rr) < 3: continue
            S = np.array([SW[(t, s, gs, yn)] for t in dd.dropna(subset=["rho"]).TF]); md = np.nanmedian(S, 0); md = md[np.isfinite(md)]; mu = np.nanmean(md)
            pmed = (1 + np.sum(np.abs(md - mu) >= abs(np.median(rr) - mu))) / (1 + len(md))
            npos = int((rr > 0).sum()); nz = int((rr != 0).sum())
            # pooled within-TF ranks
            xs, ys = [], []
            for t in dd.dropna(subset=["rho"]).TF:
                i = list(TFS).index(t); g = np.flatnonzero(genes(i, s, gs)); xs.append(rankdata(SC[s][i, g]) / len(g)); ys.append(rankdata(YS[yn][i, g]) / len(g))
            pr = np.corrcoef(np.concatenate(xs), np.concatenate(ys))[0, 1]
            dl = dd.dropna(subset=["rho"])
            PO.append(dict(score=s, gene_set=gs, y=yn, group=grp, TFs=len(rr), median_rho=np.median(rr), TFs_rho_pos=npos, sign_p=binomtest(npos, nz).pvalue if nz else np.nan, wilcoxon_p=wilcoxon(rr)[1],
                           swap_median_mean=mu, swap_median_lo=pc(md, 2.5), swap_median_hi=pc(md, 97.5), swap_median_p=pmed, pooled_within_TF_rank_r=pr,
                           rho_vs_links_spearman=spearmanr(dl.rho, dl.links)[0], rho_vs_fragments_spearman=spearmanr(dl.rho, dl.fragments, nan_policy="omit")[0]))
    PO = pd.DataFrame(PO)
    # binned scatter: largest |real - swap mean| among scores 1-3, linked genes
    c = P[P.score.str[0].isin(list("123")) & (P.gene_set == "linked genes")].copy(); c["gap"] = (c.rho - c.swap_mean).abs(); top = c.sort_values("gap", ascending=False).iloc[0]
    i = list(TFS).index(top.TF); g = np.flatnonzero(genes(i, top.score, "linked genes")); x = SC[top.score][i, g]; y = YS[top.y][i, g]
    b = pd.qcut(rankdata(x, method="ordinal"), 20, labels=False); BN = []
    for k in range(20):
        yy = y[b == k]; xx = x[b == k]; se = yy.std(ddof=1) / np.sqrt(len(yy))
        BN.append(dict(TF=top.TF, score=top.score, y=top.y, bin=k + 1, n=len(yy), score_min=xx.min(), score_max=xx.max(), score_median=np.median(xx), mean_y=yy.mean(), lo=yy.mean() - 1.96 * se, hi=yy.mean() + 1.96 * se))
    BN = pd.DataFrame(BN)
    SWT = pd.DataFrame([dict(TF=k[0], score=k[1], gene_set=k[2], y=k[3], draw=d + 1, swap_rho=v) for k, a in SW.items() for d, v in enumerate(a)])
    notes = pd.DataFrame({"note": ["m74 (SPEC.md). Spearman rho per TF between binding score and Perturb-seq z (z_top25); no cutoff, nothing fitted.", f"bootstrap {NB} resamples over genes; swap: same TF's scores vs another TF's z, {NS} draws.",
                                   "linked genes: score > 0 (score 5: any Stage 1 link); all genes: OK genes, unlinked = 0. Cells with < 20 genes dropped.", "class ABC sums: ABC sum x ABC share of the class (m72 summit rule); window-only links have no ABC score.",
                                   "broad TFs: m45 list of 10; RBBP4 and ZNF703 have no knockdown, so 8 enter.", "fragments and cells: m21 tf_evidence_table."]})
    tag = "_quick" if QUICK else ""
    with pd.ExcelWriter(f"{O}/binding_response_correlation{tag}.xlsx") as w:
        P[~P.score.str.startswith("4") & ~P.score.str.startswith("5")].to_excel(w, "per_TF", index=False); P[P.score.str[0].isin(["4", "5"])].to_excel(w, "per_TF_by_class", index=False)
        PO.to_excel(w, "pooled", index=False); SWT.to_excel(w, "swap", index=False); BN.to_excel(w, "binned", index=False); notes.to_excel(w, "notes", index=False)
    P.to_pickle(f"{O}/per_tf{tag}.pkl"); PO.to_pickle(f"{O}/pooled{tag}.pkl"); BN.to_pickle(f"{O}/binned{tag}.pkl")
    pd.set_option("display.width", 300); pd.set_option("display.max_rows", 500); pd.set_option("display.max_columns", 40)
    print(PO.round(4).to_string(index=False)); print(top.to_string()); print(BN.round(3).to_string(index=False)); print("done")
