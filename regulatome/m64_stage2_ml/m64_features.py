# m64 (SPEC.md): Stage 2 features. ABC block from the Stage 1 link table (q <= 0.05, promoter + ABC + 10 kb), R external bulk HEK293T RNA-seq (+ NTC pseudo-bulk side check), X external gene-level data; TF folds.
import sys, os, hashlib; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m48_stage1_top10k/m48_tables.py").read(); exec(s[:s.index("VERS = {")])  # TFS, UG, gi, Z, OK, AZ, kd, elem_of, TB, Le, Lg, Ls, NB, V
B = f"{R}/m64_stage2_ml"; RS = "/work/users/d/y/dyy12/XuLab/data/rnaseq_hek293t"; NT = len(TFS); NGn = len(UG)
LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score", "distance"]); LX = LX[LX.TargetGene.isin(gi)]
ABCs = LX["ABC.Score"].values.astype(float); DIST = np.abs(LX["distance"].values.astype(float)); assert len(ABCs) == len(Le)
by_el = pd.Series(np.arange(len(Le))).groupby(Le).apply(np.array).to_dict()
GLf = pd.read_csv(f"{NB}/Neighborhoods/GeneList.txt", sep="\t", usecols=["chr", "start", "end", "name", "tss"]).drop_duplicates("name", keep="last").set_index("name").reindex(UG)
TSSp = GLf.tss.values.astype(float)
ABCN = ["link", "own_promoter", "distal_abc", "window_10kb", "n_bound_abc_elements", "n_peaks_10kb", "abc_sum", "abc_max", "distal_element_dist_min", "summit_tss_dist_min", "signal_max", "signal_sum", "neglog10q_max", "signal_x_abc_max"]
FA = np.zeros((NT, NGn, len(ABCN)), np.float32); FA[:, :, 8] = 1e6; FA[:, :, 9] = 1e6; NPK = np.zeros(NT, int)
for i, t in enumerate(TFS):
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 6, 8, 9], names=["c", "s", "sig", "q", "off"]); P = P[P.q >= -np.log10(0.05)].reset_index(drop=True); NPK[i] = len(P)
    if not len(P): print(t, 0, flush=True); continue
    c5, p5, sg, qq = P.c.values.astype(str), (P.s + P.off).values, P.sig.values.astype(float), P.q.values.astype(float); e = elem_of(c5, p5)
    pk_g = []  # (peak, gene) pairs over both routes
    ue = np.unique(e[e >= 0])
    for el in ue:  # each bound element once: element-gene link rows
        rows = by_el.get(el)
        if rows is None: continue
        g = Lg[rows]; slf = Ls[rows]; ab = ABCs[rows]; ks = np.flatnonzero(e == el); smax = sg[ks].max()
        FA[i, g[slf], 1] = 1; FA[i, g[~slf], 2] = 1; np.add.at(FA[i, :, 4], g, 1); np.add.at(FA[i, :, 6], g, ab); np.maximum.at(FA[i, :, 7], g, ab)
        np.minimum.at(FA[i, :, 8], g[~slf], DIST[rows][~slf]); np.maximum.at(FA[i, :, 13], g, smax * ab)
        for k in ks: pk_g.append(np.column_stack([np.full(len(g), k), g]))
    for ch in np.unique(c5):
        if ch not in TB: continue
        tp, ix = TB[ch]; m = np.flatnonzero(c5 == ch); a = np.searchsorted(tp, p5[m] - 10000); b = np.searchsorted(tp, p5[m] + 10000, side="right")
        for k, aa, bb in zip(m, a, b):
            if bb <= aa: continue
            gg = ix[aa:bb]; FA[i, gg, 3] = 1; FA[i, gg, 5] += 1; FA[i, gg, 9] = np.minimum(FA[i, gg, 9], np.abs(p5[k] - TSSp[gg])); pk_g.append(np.column_stack([np.full(len(gg), k), gg]))
    if pk_g:
        pg = np.unique(np.vstack(pk_g), axis=0); k_, g_ = pg[:, 0], pg[:, 1]
        np.maximum.at(FA[i, :, 10], g_, sg[k_]); np.add.at(FA[i, :, 11], g_, sg[k_]); np.maximum.at(FA[i, :, 12], g_, qq[k_])
    FA[i, :, 0] = (FA[i, :, 1] + FA[i, :, 2] + FA[i, :, 3]) > 0
    print(t, len(P), int(FA[i, :, 0].sum()), flush=True)
FA[~OK] = 0; FA[~OK, 8] = 1e6; FA[~OK, 9] = 1e6
LINK = FA[:, :, 0] > 0; POS = OK & (AZ >= 2)
assert int(LINK.sum()) == 183470, int(LINK.sum()); assert int((LINK & POS).sum()) == 17820, int((LINK & POS).sum()); assert int(POS.sum()) == 63954, int(POS.sum())
assert np.allclose(FA[:, :, 10][LINK] > 0, True), "linked pair without peak strength"
print("sanity passed: links 183,470, in both 17,820, positives 63,954; TFs without links", int((LINK.sum(1) == 0).sum()), flush=True)

# R: external bulk RNA-seq (symbol level), TPM -> log2(TPM + 1), mean of 4 wild-type samples
fp = pd.read_csv(f"{RS}/GSE197081_gene_fpkm.txt.gz", sep="\t", usecols=["gene_id", "gene_name", "gene_length"]).drop_duplicates("gene_id")
rc = pd.read_csv(f"{RS}/GSE197081_gene_readcount.txt.gz", sep="\t").merge(fp, on="gene_id", how="inner")
def tpm(cnt, length): rpk = cnt / (length / 1e3); return rpk / rpk.sum() * 1e6
A1 = pd.DataFrame({c: tpm(rc[c].values.astype(float), rc.gene_length.values.astype(float)) for c in ["WT1_293T", "WT2_293T"]}); A1["sym"] = rc.gene_name.values; A1 = A1.groupby("sym").sum()
r2 = pd.read_csv(f"{RS}/GSE135505_readcounts_unfiltered.txt.gz", sep="\t")
A2 = pd.DataFrame({c: tpm(r2[c].values.astype(float), r2.width.values.astype(float)) for c in ["WT_1", "WT_2"]}); A2["sym"] = r2.gene.values; A2 = A2.groupby("sym").sum()
L1, L2 = np.log2(A1 + 1).mean(1), np.log2(A2 + 1).mean(1); EXT = pd.concat([L1.rename("a"), L2.rename("b")], axis=1).mean(1)  # mean of the two studies where both exist
print("external bulk: GSE197081 symbols", len(L1), "GSE135505 symbols", len(L2), "| universe genes covered: both", int(np.isin(UG, L1.index[L1.index.isin(L2.index)]).sum()), "any", int(np.isin(UG, EXT.index).sum()), "of", NGn, flush=True)
c12 = L1.index.intersection(L2.index); print("Spearman GSE197081 vs GSE135505 (shared symbols, n=%d): %.3f" % (len(c12), spearmanr(L1[c12], L2[c12])[0]), flush=True)
f3 = pd.read_csv(f"{RS}/GSE152177_RNAseq_FPKMMatrix.txt.gz", sep="\t"); f3 = np.log2(f3 + 1).mean(1); f3 = f3.groupby(f3.index.map(fp.set_index("gene_id").gene_name)).sum() if False else f3
f3.index = f3.index.map(lambda x: str(x).split(".")[0]); f3 = f3.groupby(f3.index.map(fp.set_index("gene_id").gene_name.to_dict())).mean()
cu = [g for g in UG if g in EXT.index and g in f3.index]; print("Spearman main external vs GSE152177 (universe, n=%d): %.3f" % (len(cu), spearmanr(EXT[cu], f3[cu])[0]), flush=True)
r_ext = EXT.reindex(UG).values.astype(float); miss = np.isnan(r_ext); r_ext[miss] = 0.0; print("universe genes without external value (set to 0):", int(miss.sum()), flush=True)
r_ntc = ex.astype(float)  # m48: NTC pseudo-bulk mean log1p CP10k (all-cell NTC)
cn = ~miss; print("Spearman external vs NTC pseudo-bulk (universe): %.3f" % spearmanr(r_ext[cn], r_ntc[cn])[0], flush=True)
ntc_all = pd.Series(kd["ntc_mean"], index=kd["genes"].astype(str)); ntc_all = ntc_all[~ntc_all.index.duplicated(keep="last")]
OWNX = {"HP1": ["CBX1", "CBX3", "CBX5"], "ZUFSP": ["ZUP1", "ZUFSP"]}
def tfv(S, t):
    v = [S[g] for g in OWNX.get(t, [t]) if g in S.index]; return float(np.mean(v)) if v else np.nan
tf_ext = np.array([tfv(EXT, t) for t in TFS]); tf_ntc = np.array([tfv(ntc_all, t) for t in TFS])
print("TFs without external own expression:", [t for t, v in zip(TFS, tf_ext) if np.isnan(v)], "| without NTC:", [t for t, v in zip(TFS, tf_ntc) if np.isnan(v)], flush=True)
tf_ext = np.nan_to_num(tf_ext); tf_ntc = np.nan_to_num(tf_ntc)

# X: m18 block A + gene length + distance to nearest other TSS
GA = np.load(f"{R}/m18_ml_v2/features/gene_A.npz"); IX = np.load(f"{R}/m18_ml_v2/features/index.npz", allow_pickle=True)
XA = pd.DataFrame(GA["X"], index=IX["genes"].astype(str), columns=GA["names"].astype(str)).reindex(UG); assert XA.notna().all().all()
glen = (GLf.end - GLf.start).values.astype(float); nn = np.full(NGn, 1e7)
for ch, (tp, ix) in TB.items():
    d = np.diff(tp); left = np.r_[np.inf, d]; right = np.r_[d, np.inf]; nn[ix] = np.minimum(np.minimum(left, right), 1e7)
XX = np.column_stack([XA.values, glen, nn]).astype(np.float32); XN = list(XA.columns) + ["gene_length", "nearest_other_tss_dist"]

# split: split_v1 sets, TF folds (dev), chromosome folds (m18)
SP = pd.read_csv(f"{R}/m6_improve/split_v1.tsv", sep="\t").set_index("tf")["set"].reindex(TFS); assert SP.notna().all()
dev = [t for t in TFS if SP[t] == "development"]; tst = [t for t in TFS if SP[t] == "heldout"]; assert len(dev) == 43 and len(tst) == 20
rng = np.random.default_rng(20261207); npk = dict(zip(TFS, NPK)); order = sorted(dev, key=lambda t: (npk[t], t)); fold = {}
for b0 in range(0, len(order), 5):
    blk = order[b0:b0 + 5]; lab = rng.permutation(5)[:len(blk)]
    for t, l in zip(blk, lab): fold[t] = int(l)
TFF = pd.DataFrame({"tf": TFS, "set": [SP[t] for t in TFS], "peaks_q005": NPK, "stage1_links": LINK.sum(1), "fold": [fold.get(t, -1) for t in TFS]})
TFF.to_csv(f"{B}/tf_folds.tsv", sep="\t", index=False); h = hashlib.sha256(open(f"{B}/tf_folds.tsv", "rb").read()).hexdigest(); open(f"{B}/tf_folds.tsv.sha256", "w").write(h + "  tf_folds.tsv\n")
print(TFF.groupby(["set", "fold"]).agg(n=("tf", "size"), peaks=("peaks_q005", "median"), links=("stage1_links", "sum")).to_string(), "\nsha256", h, flush=True)
CF = pd.read_csv(f"{R}/m18_ml_v2/folds.tsv", sep="\t").set_index("gene")["fold"].reindex(UG); assert CF.notna().all(); CF = CF.values.astype(int)
# fold-change label (m64 Amendment 1): log2((KD CP10k + 0.1)/(NTC CP10k + 0.1)), mean over the TF's units (m50 / m57)
FU = np.load(f"{R}/m50_stage1_log2fc/out/unit_mean_cp10k.npz", allow_pickle=True); u_ = FU["units"].astype(str); g_ = pd.Series(np.arange(len(FU["genes"])), index=FU["genes"].astype(str)); g_ = g_[~g_.index.duplicated(keep="last")]; cc = g_.reindex(UG).values; mc = ~np.isnan(cc); ci = cc[mc].astype(int)
AL = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; D_ = {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); a[mc] = np.log2((FU["kd_cp10k"][k][ci] + .1) / (FU["ntc_cp10k"][k][ci] + .1)); D_.setdefault(t, []).append(a)
LFC = np.nan_to_num(np.vstack([np.mean(D_[t], 0) for t in TFS])).astype(np.float32); LFC[~OK] = 0
print("fold change 50 % (i) positives:", int((OK & ((LFC >= np.log2(1.5)) | (LFC <= -1))).sum()), "| (ii):", int((OK & (np.abs(LFC) >= np.log2(1.5))).sum()), flush=True)
np.savez_compressed(f"{B}/out/features.npz", tfs=np.array(TFS), genes=UG, Z=Z.astype(np.float32), OK=OK, FA=FA, abc_names=np.array(ABCN), r_ext=r_ext, r_ntc=r_ntc, tf_ext=tf_ext, tf_ntc=tf_ntc,
                    XX=XX, x_names=np.array(XN), tf_set=np.array([SP[t] for t in TFS]), tf_fold=np.array([fold.get(t, -1) for t in TFS]), chrom_fold=CF, npk=NPK, LFC=LFC)
print("done", flush=True)
