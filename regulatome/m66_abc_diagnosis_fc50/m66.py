# m66 (SPEC.md): why the Stage 1 ABC Regulome scores low against Perturb-seq at fold change 50 %. Plain tables a-g.
import sys, os, itertools; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])  # CUR, PROM, DIS, WIN, DMIN, S_cur, OK, Z, AZ, LFC, NPK, TFS, UG, ex, rule_abc, window, V, TB, TSSc, TSSp
B = f"{R}/m66_abc_diagnosis_fc50"; O = f"{B}/out"; os.makedirs(O, exist_ok=True); TFS = list(TFS); UGa = np.asarray(UG)
L = CUR & OK; assert int(L.sum()) == 183470
TI = OK & ((LFC >= np.log2(1.5)) | (LFC <= -1)); TII = OK & (np.abs(LFC) >= np.log2(1.5)); TZ = OK & (AZ >= 2); assert int((L & TZ).sum()) == 17820
LABS = [("fold change 50 % (i) literal: up >= 1.5x or down <= 0.5x", TI), ("fold change 50 % (ii) symmetric: up >= 1.5x or down <= 1/1.5x", TII), ("|z| >= 2", TZ)]
UPs = {LABS[0][0]: OK & (LFC >= np.log2(1.5)), LABS[1][0]: OK & (LFC >= np.log2(1.5)), LABS[2][0]: TZ & (np.nan_to_num(Z) > 0)}
def tab(group, split, Lm, T, M=None, extra=None):
    M = np.ones_like(OK) if M is None else M; P = OK & M; l = (Lm & P).sum(); t = (T & P).sum(); ib = (Lm & T & P).sum()
    d = {"group": group, "split": split, "pairs": int(P.sum()), "links": int(l), "targets": int(t), "in both": int(ib), "precision %": 100 * ib / l if l else np.nan, "recall %": 100 * ib / t if t else np.nan,
         "share of pairs that are targets %": 100 * t / P.sum() if P.sum() else np.nan, "share of pairs that are linked %": 100 * l / P.sum() if P.sum() else np.nan}
    if extra: d.update(extra)
    return d
def run(fn):
    out = []
    for lab, T in LABS: out += [dict(r, **{"Perturb-seq targets": lab}) for r in fn(lab, T)]
    df = pd.DataFrame(out); c = ["Perturb-seq targets"] + [x for x in df.columns if x != "Perturb-seq targets"]; return df[c]
GENE = lambda m: np.broadcast_to(m[None, :], OK.shape)
# b. expression decile (NTC pseudo-bulk, gene level)
dec = pd.qcut(pd.Series(ex).rank(method="first"), 10, labels=False).values
def fb(lab, T):
    r = [tab("all", "all genes", L, T)]
    for d in range(10):
        M = GENE(dec == d); x = tab("control-expression decile (NTC pseudo-bulk mean)", f"decile {d + 1} ({'lowest' if d == 0 else 'highest' if d == 9 else ''})".replace(" ()", ""), L, T, M)
        x["share of all targets in this decile %"] = 100 * (T & M).sum() / T.sum(); x["share of all links in this decile %"] = 100 * (L & M).sum() / L.sum(); r.append(x)
    return r
SB = run(fb)
# c. genes that respond to many knockdowns
def fc(lab, T):
    ntf = T.sum(0); r = [tab("all", "all genes", L, T)]
    for lo, hi in ((0, 0), (1, 1), (2, 4), (5, 9), (10, 19), (20, 63)):
        M = GENE((ntf >= lo) & (ntf <= hi)); x = tab("genes by number of TFs (of 63) for which the gene is a target", f"{lo}" if lo == hi else f"{lo}-{hi}", L, T, M); x["genes"] = int(((ntf >= lo) & (ntf <= hi)).sum()); x["share of all target calls %"] = 100 * (T & M).sum() / T.sum(); r.append(x)
    r.append(tab("genes removed", "without genes that are targets for >= 10 TFs", L, T, GENE(ntf < 10), {"genes": int((ntf < 10).sum()), "share of all target calls %": 100 * (T & GENE(ntf < 10)).sum() / T.sum()}))
    return r
SC_ = run(fc)
# d. overlap of lists between TFs
WL = np.flatnonzero(L.sum(1) > 0)
def jacc(M, idx):
    v = [((M[a] & M[b]).sum() / (M[a] | M[b]).sum()) for a, b in itertools.combinations(idx, 2) if (M[a] | M[b]).sum()]; return float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75))
DD = []
nl = L[WL].sum(0); half = len(WL) / 2; j = jacc(L, WL)
DD.append({"list": "our Stage 1 links", "TFs": len(WL), "genes linked by >= 1 TF": int((nl > 0).sum()), "genes linked by >= half of the TFs": int((nl >= half).sum()), "share of all links going to genes linked by >= half of the TFs %": 100 * nl[nl >= half].sum() / nl.sum(),
           "median Jaccard between two TFs' lists": j[0], "Jaccard 25-75 %": f"{j[1]:.3f}-{j[2]:.3f}"})
for lab, T in LABS:
    wt = np.flatnonzero(T.sum(1) > 0); nt = T[wt].sum(0); h = len(wt) / 2; jt = jacc(T, wt)
    DD.append({"list": f"Perturb-seq targets, {lab}", "TFs": len(wt), "genes linked by >= 1 TF": int((nt > 0).sum()), "genes linked by >= half of the TFs": int((nt >= h).sum()), "share of all links going to genes linked by >= half of the TFs %": 100 * nt[nt >= h].sum() / nt.sum(),
               "median Jaccard between two TFs' lists": jt[0], "Jaccard 25-75 %": f"{jt[1]:.3f}-{jt[2]:.3f}"})
DD = pd.DataFrame(DD).rename(columns={"genes linked by >= 1 TF": "genes in >= 1 TF's list", "genes linked by >= half of the TFs": "genes in >= half of the TFs' lists", "share of all links going to genes linked by >= half of the TFs %": "share of all list entries on genes in >= half of the lists %"})
# e. splits: link type, nearest summit distance, peak strength rank, up / down
NS_ = np.full(OK.shape, np.inf)
for i, t in enumerate(TFS):
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 8, 9], names=["c", "s", "q", "off"]); P = P[P.q >= -np.log10(0.05)]
    for ch, Pc in P.groupby("c"):
        if ch not in TB: continue
        sm = np.sort((Pc.s + Pc.off).values.astype(float)); tp, ix = TB[ch]; k = np.searchsorted(sm, tp); lo = np.abs(tp - sm[np.maximum(k - 1, 0)]); hi = np.abs(sm[np.minimum(k, len(sm) - 1)] - tp); NS_[i, ix] = np.minimum(lo, hi)
C2 = DIS & ~PROM
def topn(n):
    K = np.zeros_like(L)
    for i in range(len(TFS)): g = np.flatnonzero(L[i]); K[i, g[np.argsort(-S_cur[i, g], kind="stable")][:n]] = True
    return K
def fe(lab, T):
    r = [tab("all", "all Stage 1 links", L, T)]
    for nm, M in (("own promoter", PROM), ("distal ABC element < 10 kb (no promoter summit)", C2 & (DMIN < 10e3)), ("distal ABC element 10-50 kb", C2 & (DMIN >= 10e3) & (DMIN < 50e3)), ("distal ABC element 50-200 kb", C2 & (DMIN >= 50e3) & (DMIN < 200e3)), ("distal ABC element > 200 kb", C2 & (DMIN >= 200e3)), ("10 kb window only", WIN[10] & ~PROM & ~DIS)):
        r.append(tab("link type (exclusive)", nm, L & M, T))
    for lo, hi in ((0, 1e3), (1e3, 5e3), (5e3, 10e3), (10e3, 50e3), (50e3, 200e3), (200e3, np.inf)):
        r.append(tab("distance from the TSS to the nearest q <= 0.05 summit (linked genes)", f"{lo / 1e3:g}-{hi / 1e3:g} kb" if np.isfinite(hi) else f"> {lo / 1e3:g} kb", L & (NS_ >= lo) & (NS_ < hi), T))
    for n in (100, 250, 500, 1000, 2000): r.append(tab("strongest linked genes per TF (peak signalValue)", f"top {n:,} genes per TF", topn(n), T))
    U = UPs[lab]; r.append(tab("direction of the target", "up targets only", L, T & U)); r.append(tab("direction of the target", "down targets only", L, T & ~U))
    return r
SE = run(fe)
# f. per TF
RP = pd.read_excel(f"{R}/m57_stage1_q_cutoff/out/stage1_precision_recall_report.xlsx", sheet_name="per_TF").set_index("TF")
PF = pd.DataFrame({"TF": TFS, "peaks (q <= 0.05)": NPK, "our linked genes": L.sum(1), "top-25% cells": RP.reindex(TFS)["top-25% cells"].values, "on-target knockdown %": RP.reindex(TFS)["on-target knockdown % (top-25% cells)"].values})
for lab, T in LABS:
    sh = lab.split(":")[0]; ib = (L & T).sum(1); PF[f"{sh}: targets"] = T.sum(1); PF[f"{sh}: in both"] = ib; PF[f"{sh}: precision %"] = np.where(L.sum(1) > 0, 100 * ib / np.maximum(L.sum(1), 1), np.nan); PF[f"{sh}: recall %"] = np.where(T.sum(1) > 0, 100 * ib / np.maximum(T.sum(1), 1), np.nan)
SP = []
for lab, _ in LABS:
    sh = lab.split(":")[0]
    for m in ("precision %", "recall %"):
        for v in ("on-target knockdown %", "top-25% cells", f"{sh}: targets", "peaks (q <= 0.05)", "our linked genes"):
            d = PF[[f"{sh}: {m}", v]].dropna(); rho, p = spearmanr(d.iloc[:, 0], d.iloc[:, 1]); SP.append({"Perturb-seq targets": lab, "measure": m, "against": v, "TFs": len(d), "Spearman rho": rho, "p": p})
SP = pd.DataFrame(SP)
# g. bulk ChIP (HEK293T / HEK293), same link rule, beside ours
D = "/work/users/d/y/dyy12/XuLab/data"
REF = {"CTCF": ("CTCF_HEK293T_GSE103651_peaks.bed", "HEK293T, GSE103651 ChIP-nexus"), "ZNF282": ("ZNF282_HEK293_peaks.bed", "HEK293T, GSM2466515 HA-tag ChIP-exo"), "MAZ": ("MAZ_HEK293_peaks.bed", "HEK293, ENCODE ENCFF529XTF"),
       "ZIC2": ("ZIC2_HEK293_peaks.bed", "HEK293, ENCODE ENCFF359GIY"), "ZNF777": ("ZNF777_HEK293_peaks.bed", "HEK293, ENCODE ENCFF735CAY"), "ZBTB7A": ("ZBTB7A_HEK293_peaks.bed", "HEK293, ENCODE ENCFF114DGV"), "SETDB1": ("SETDB1_HEK293_peaks.bed", "HEK293, ENCODE reads ENCFF000ZTR (cell line from file name)")}
SG = []
for t, (f, cell) in REF.items():
    if t not in TFS: continue
    i = TFS.index(t); P = pd.read_csv(f"{D}/{f}", sep="\t", header=None, usecols=[0, 1, 6, 9], names=["c", "s", "sig", "off"]); P["rk"] = P.sig.rank(ascending=False, method="first")
    sets = [("our HITAG peaks, q <= 0.05", None)] + [(f"bulk ChIP ({cell}), full file", P), (f"bulk ChIP ({cell}), top N = our q <= 0.05 peak number", P[P.rk <= max(NPK[i], 1)])]
    for nm, x in sets:
        if x is None: Lt = L[i]; npk = int(NPK[i])
        else:
            c5, p5 = x.c.values.astype(str), (x.s + x.off).values; A_, _ = rule_abc(c5, p5); Lt = (A_ | window(c5, p5, 10000)) & OK[i]; npk = len(x)
        for lab, T in LABS:
            ib = int((Lt & T[i]).sum()); SG.append({"TF": t, "peak set": nm, "peaks": npk, "Perturb-seq targets": lab, "links": int(Lt.sum()), "targets": int(T[i].sum()), "in both": ib, "precision %": 100 * ib / Lt.sum() if Lt.sum() else np.nan, "recall %": 100 * ib / T[i].sum() if T[i].sum() else np.nan,
                                                       "share of the TF's genes that are targets %": 100 * T[i].sum() / OK[i].sum(), "share of the TF's genes that are linked %": 100 * Lt.sum() / OK[i].sum()})
SG = pd.DataFrame(SG)
# a. benchmark reproducibility (halves, m66_halves.py)
H = np.load(f"{O}/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(UGa).values; assert np.isfinite(gx).all(); gx = gx.astype(int)  # duplicate symbols: keep last, as m50
AL = {"CBX1": "HP1", "CBX3": "HP1", "CBX5": "HP1", "ZUP1": "ZUFSP"}; grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
SA = []
for s_ in range(H["z_a"].shape[1]):
    ZA = np.vstack([H["z_a"][grp[t], s_][:, gx].mean(0) for t in TFS]); ZB = np.vstack([H["z_b"][grp[t], s_][:, gx].mean(0) for t in TFS]); LA_ = np.vstack([H["lfc_a"][grp[t], s_][:, gx].mean(0) for t in TFS]); LB_ = np.vstack([H["lfc_b"][grp[t], s_][:, gx].mean(0) for t in TFS])
    for lab, fa, fb_ in (("fold change 50 % (i)", lambda x: (x >= np.log2(1.5)) | (x <= -1), None), ("fold change 50 % (ii)", lambda x: np.abs(x) >= np.log2(1.5), None), ("|z| >= 2 (per half)", lambda x: np.abs(x) >= 2, None)):
        if lab.startswith("|z|"): A_, B_ = OK & fa(ZA), OK & fa(ZB)
        else: A_, B_ = OK & fa(LA_), OK & fa(LB_)
        both = (A_ & B_).sum(1); na = A_.sum(1); pt = [both[i] / na[i] for i in range(len(TFS)) if na[i] > 0]
        SA.append({"targets": lab, "split": s_ + 1, "targets in half A (pooled)": int(na.sum()), "targets in half B (pooled)": int(B_.sum()), "in both halves": int(both.sum()), "share of half-A targets also in half B, pooled %": 100 * both.sum() / max(na.sum(), 1),
                   "share, per-TF median %": 100 * float(np.median(pt)) if pt else np.nan, "TFs with >= 1 half-A target": len(pt)})
SA = pd.DataFrame(SA)
SAs = SA.groupby("targets").agg(**{"splits": ("split", "size"), "targets in half A, mean": ("targets in half A (pooled)", "mean"), "in both halves, mean": ("in both halves", "mean"), "pooled share % mean": ("share of half-A targets also in half B, pooled %", "mean"), "pooled share % min": ("share of half-A targets also in half B, pooled %", "min"), "pooled share % max": ("share of half-A targets also in half B, pooled %", "max"), "per-TF median share % mean": ("share, per-TF median %", "mean")}).reset_index()
NOTES = ["Stage 1 links: lab MACS2 peaks q <= 0.05, promoter + ABC + 10 kb (183,470 links; 63 TFs, 56 with links; 11,228 genes; own gene removed). Main Perturb-seq targets: fold change 50 % (i) up >= 1.5x or down <= 0.5x; (ii) symmetric and |z| >= 2 beside it.",
         "Fold change = (mean CP10k in the TF's top-25 % sgRNA cells + 0.1) / (GEM-weighted mean CP10k of non-targeting cells of the same lanes + 0.1), log2 averaged over the TF's units (m50).",
         "Every table: pairs = TF x gene pairs in the group; links; targets; in both; precision = in both / links; recall = in both / targets; share of pairs that are targets; share of pairs that are linked.",
         "a: each unit's top-25 % cells split into two random halves, 10 splits (numpy default_rng(20261207)); per half, fold change and z against the GEM-weighted NTC reference of that half's lanes (z with the m23 within-GEM NTC variance, not double-centred). A half has half the cells, so a per-half |z| >= 2 corresponds to a larger change than |z| >= 2 on all cells.",
         "b: deciles of the gene's mean expression in all non-targeting cells (log1p CP10k), over the 11,228 genes.",
         "c: for each gene, the number of the 63 TFs for which it is a target.",
         "d: Jaccard over all pairs of TFs with a non-empty list (56 for our links).",
         "e: link type as m57 (exclusive: own promoter; else distal ABC element by the distance of its nearest bound distal element; else 10 kb window only). Nearest summit: distance from the gene's TSS to the nearest q <= 0.05 summit of the TF. Strength: genes ranked by the strongest linking peak signalValue within the TF.",
         "f: knockdown % and cells from m57 per_TF; Spearman over TFs with a value.",
         "g: bulk ChIP peak files as m47 (HEK293T or HEK293, each labelled); same link rule (promoter + ABC + 10 kb); full file and the top N peaks by signalValue with N = our q <= 0.05 peak number of that TF."]
X = f"{O}/stage1_abc_diagnosis_fc50.xlsx"
with pd.ExcelWriter(X) as w:
    SAs.to_excel(w, sheet_name="a_reproducibility", index=False); SA.to_excel(w, sheet_name="a_per_split", index=False); SB.to_excel(w, sheet_name="b_expression", index=False); SC_.to_excel(w, sheet_name="c_many_knockdowns", index=False); DD.to_excel(w, sheet_name="d_list_overlap", index=False)
    SE.to_excel(w, sheet_name="e_splits", index=False); PF.to_excel(w, sheet_name="f_per_TF", index=False); SP.to_excel(w, sheet_name="f_spearman", index=False); SG.to_excel(w, sheet_name="g_bulk_chip", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 400); pd.set_option("display.max_colwidth", 60)
m = lambda d: d[d["Perturb-seq targets"] == LABS[0][0]].drop(columns=["Perturb-seq targets"]).round(2).to_string(index=False)
print(SAs.round(2).to_string(index=False)); print(m(SB)); print(m(SC_)); print(DD.round(3).to_string(index=False)); print(m(SE)); print(SP[SP["Perturb-seq targets"] == LABS[0][0]].round(3).to_string(index=False)); print(SG[SG["Perturb-seq targets"] == LABS[0][0]].round(2).to_string(index=False)); print("done")
