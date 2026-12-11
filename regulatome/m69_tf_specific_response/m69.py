# m69 (SPEC.md): TF-specific response test, side check. Blocks A-F.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import rankdata
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
B_ = f"{R}/m69_tf_specific_response"; OUT = f"{B_}/out"; os.makedirs(OUT, exist_ok=True)
TFS = list(TFS); NT = len(TFS); L = CUR & OK; SEED = 20261211
Zr = np.nan_to_num(Z); Zr[~OK] = 0; AZr = np.abs(Zr)
T2 = OK & (AZr >= 2); T3 = OK & (AZr >= 3); assert int(T2.sum()) == 63954 and int((L & T2).sum()) == 17820
PZ = np.zeros_like(AZr)
for i in range(NT): ok = OK[i]; PZ[i, ok] = (rankdata(AZr[i, ok]) - 0.5) / ok.sum()
QK = os.environ.get("M69_QUICK") == "1"; ALL = np.arange(NT); TL = [("|z| >= 2", T2), ("|z| >= 3", T3)]

def gstats(Lm, rows, T):
    O_ = OK[rows]; Lm = Lm & O_; Tm = T[rows] & O_
    n = O_.sum(0); nl = Lm.sum(0); g = (nl >= 1) & (nl < n); a = (Lm & Tm).sum(0); t = Tm.sum(0)
    A_ = np.where(O_, AZr[rows], 0); P_ = np.where(O_, PZ[rows], 0); zl = (A_ * Lm).sum(0); za = A_.sum(0); pl = (P_ * Lm).sum(0); pa = P_.sum(0)
    a, nl, t, n = a[g], nl[g], t[g], n[g]; b = nl - a; c = t - a; d = n - nl - c
    return dict(a=a, b=b, c=c, d=d, n=n, dz=zl[g] / nl - (za[g] - zl[g]) / (n - nl), dp=pl[g] / nl - (pa[g] - pl[g]) / (n - nl))
def summ(q, idx=slice(None)):
    a, b, c, d, n = (q[k][idx].astype(float) for k in "abcdn")
    return dict(share_l=100 * a.sum() / (a + b).sum(), share_u=100 * c.sum() / (c + d).sum(), cmh=(a * d / n).sum() / (b * c / n).sum(), dz=q["dz"][idx].mean(), dp=q["dp"][idx].mean())
def boot(q, nb=1000):
    nb = 20 if QK else nb
    rng = np.random.default_rng(SEED); G = len(q["a"]); return pd.DataFrame([summ(q, rng.integers(0, G, G)) for _ in range(nb)])
def derange(k, nb, rng):
    out = []
    while len(out) < nb:
        p = rng.permutation(k)
        if (p != np.arange(k)).all(): out.append(p)
    return np.array(out)
def b1(Lm, rows, T):
    C = Lm.astype(np.int32) @ T[rows].T.astype(np.int32); P = derange(len(rows), 1000, np.random.default_rng(SEED)); return int(np.trace(C)), C[P, np.arange(len(rows))].sum(1), C
def b2(Lm, rows, ns, burn, thin):
    if QK: ns, burn, thin = 5, 50, 5
    rng = np.random.default_rng(SEED); k = len(rows); S = [np.flatnonzero(Lm[j]) for j in range(k)]
    def trade():
        a, b = rng.choice(k, 2, replace=False); A, Bb = S[a], S[b]
        ao = np.setdiff1d(A, Bb, assume_unique=True); bo = np.setdiff1d(Bb, A, assume_unique=True)
        if not len(ao) or not len(bo): return
        ab = np.intersect1d(A, Bb, assume_unique=True); pool = np.concatenate([ao, bo]); rng.shuffle(pool)
        S[a] = np.sort(np.concatenate([ab, pool[:len(ao)]])); S[b] = np.sort(np.concatenate([ab, pool[len(ao):]]))
    for _ in range(burn): trade()
    res = []
    for _ in range(ns):
        for _ in range(thin): trade()
        M = np.zeros((k, NGn), bool)
        for j in range(k): M[j, S[j]] = True
        assert (M.sum(1) == Lm.sum(1)).all() and (M.sum(0) == Lm.sum(0)).all()
        r = {f"in both {nm}": int((M & T[rows]).sum()) for nm, T in TL}
        s2 = summ(gstats(M, rows, T2)); s3 = summ(gstats(M, rows, T3)); r.update({"CMH OR |z| >= 2": s2["cmh"], "CMH OR |z| >= 3": s3["cmh"], "mean |z| linked - unlinked": s2["dz"], "mean |z| percentile linked - unlinked": s2["dp"]})
        res.append(r)
    return pd.DataFrame(res)
def nullrow(name, null_kind, stat, obs, null):
    null = np.asarray(null, float); return {"link set": name, "null": null_kind, "statistic": stat, "observed": obs, "null mean": null.mean(), "observed / null mean": obs / null.mean() if null.mean() else np.nan,
                                           "null 2.5 %": np.percentile(null, 2.5), "null 97.5 %": np.percentile(null, 97.5), "empirical p (one-sided, >=)": (1 + (null >= obs).sum()) / (1 + len(null)), "null samples": len(null)}
RA, RB = [], []
def report(name, Lm, rows, ns, burn, thin):
    print("report", name, int(Lm.sum()), flush=True); out = {}
    for nm, T in TL:
        q = gstats(Lm, rows, T); sm = summ(q); bt = boot(q); out[nm] = sm
        RA.append({"link set": name, "benchmark": nm, "genes (linked to >= 1 TF, not all)": len(q["a"]), "linked pairs": int((q["a"] + q["b"]).sum()), "unlinked pairs": int((q["c"] + q["d"]).sum()),
                   "share of linked pairs that are targets %": sm["share_l"], "share of unlinked pairs that are targets %": sm["share_u"], "CMH OR (stratified by gene)": sm["cmh"], "CMH OR 2.5 %": bt.cmh.quantile(.025), "CMH OR 97.5 %": bt.cmh.quantile(.975),
                   "mean |z| linked - unlinked (within gene)": sm["dz"], "dz 2.5 %": bt.dz.quantile(.025), "dz 97.5 %": bt.dz.quantile(.975), "mean |z| percentile within TF, linked - unlinked": sm["dp"], "dp 2.5 %": bt.dp.quantile(.025), "dp 97.5 %": bt.dp.quantile(.975)})
        obs, null, C = b1(Lm, rows, T); RB.append(nullrow(name, "B1 derangement (lists moved between TFs)", f"in both {nm}", obs, null)); out[f"C {nm}"] = C
    nb = b2(Lm, rows, ns, burn, thin)
    for nm, T in TL: RB.append(nullrow(name, "B2 margin-kept swap (TF list sizes and gene link counts kept)", f"in both {nm}", int((Lm & T[rows]).sum()), nb[f"in both {nm}"]))
    RB.append(nullrow(name, "B2 margin-kept swap (TF list sizes and gene link counts kept)", "CMH OR |z| >= 2", out["|z| >= 2"]["cmh"], nb["CMH OR |z| >= 2"]))
    RB.append(nullrow(name, "B2 margin-kept swap (TF list sizes and gene link counts kept)", "CMH OR |z| >= 3", out["|z| >= 3"]["cmh"], nb["CMH OR |z| >= 3"]))
    RB.append(nullrow(name, "B2 margin-kept swap (TF list sizes and gene link counts kept)", "mean |z| linked - unlinked", out["|z| >= 2"]["dz"], nb["mean |z| linked - unlinked"]))
    RB.append(nullrow(name, "B2 margin-kept swap (TF list sizes and gene link counts kept)", "mean |z| percentile linked - unlinked", out["|z| >= 2"]["dp"], nb["mean |z| percentile linked - unlinked"]))
    return out

# A + B, main
MAIN = report("Stage 1 links, all 63 TFs", L, ALL, 1000, 20000, 300)
# D per TF (B1 matrices)
PT = []
for nm, T in TL:
    C = MAIN[f"C {nm}"]; nl = L.sum(1)
    for i in range(NT):
        if nl[i] == 0: continue
        oth = [j for j in range(NT) if j != i and nl[j] > 0]; po = C[i, i] / nl[i]; pr = np.mean([C[j, i] / nl[j] for j in oth])
        PT.append({"benchmark": nm, "TF": TFS[i], "links": int(nl[i]), "targets": int(T[i].sum()), "in both": int(C[i, i]), "precision own list %": 100 * po, "mean precision of the other TFs' lists %": 100 * pr, "own / others": po / pr if pr else np.nan,
                   "share of the other lists with precision >= own": np.mean([C[j, i] / nl[j] >= po for j in oth])})
PT = pd.DataFrame(PT)
# D breakdowns
C2 = DIS & ~PROM
def topn(n):
    K = np.zeros_like(L)
    for i in range(NT): g = np.flatnonzero(L[i]); K[i, g[np.argsort(-S_cur[i, g], kind="stable")][:n]] = True
    return K
SUB = [("own promoter", L & PROM), ("distal ABC < 10 kb (no promoter summit)", L & C2 & (DMIN < 10e3)), ("distal ABC 10-50 kb", L & C2 & (DMIN >= 10e3) & (DMIN < 50e3)), ("distal ABC > 50 kb", L & C2 & (DMIN >= 50e3)),
       ("10 kb window only", L & WIN[10] & ~PROM & ~DIS), ("top 100 linked genes per TF by peak strength", topn(100)), ("top 500 linked genes per TF by peak strength", topn(500)), ("top 2,000 linked genes per TF by peak strength", topn(2000))]
for nm, M in SUB: report(nm, M, ALL, 200, 10000, 200)
BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]; NB_ = np.array([i for i, t in enumerate(TFS) if t not in BROAD]); print("broad TFs in the 63:", [t for t in BROAD if t in TFS], flush=True)
report(f"Stage 1 links, without the broad TFs ({len(NB_)} TFs)", L[NB_], NB_, 200, 10000, 200)
# E bulk ChIP
D = "/work/users/d/y/dyy12/XuLab/data"
REF = {"CTCF": ("CTCF_HEK293T_GSE103651_peaks.bed", "HEK293T, GSE103651 ChIP-nexus"), "ZNF282": ("ZNF282_HEK293_peaks.bed", "HEK293T, GSM2466515 HA-tag ChIP-exo"), "MAZ": ("MAZ_HEK293_peaks.bed", "HEK293, ENCODE ENCFF529XTF"),
       "ZIC2": ("ZIC2_HEK293_peaks.bed", "HEK293, ENCODE ENCFF359GIY"), "ZNF777": ("ZNF777_HEK293_peaks.bed", "HEK293, ENCODE ENCFF735CAY"), "ZBTB7A": ("ZBTB7A_HEK293_peaks.bed", "HEK293, ENCODE ENCFF114DGV"), "SETDB1": ("SETDB1_HEK293_peaks.bed", "HEK293, ENCODE reads ENCFF000ZTR (cell line from file name)")}
ER = np.array([TFS.index(t) for t in REF if t in TFS]); LC = np.zeros((len(ER), NGn), bool); EI = []
for k, i in enumerate(ER):
    t = TFS[i]; P = pd.read_csv(f"{D}/{REF[t][0]}", sep="\t", header=None, usecols=[0, 1, 9], names=["c", "s", "off"]); c5, p5 = P.c.values.astype(str), (P.s + P.off).values; A_, _ = rule_abc(c5, p5); LC[k] = (A_ | window(c5, p5, 10000)) & OK[i]
    EI.append({"TF": t, "ChIP source": REF[t][1], "ChIP peaks": len(P), "ChIP links": int(LC[k].sum()), "our q <= 0.05 peaks": int(NPK[i]), "our links": int(L[i].sum())})
report(f"bulk ChIP links ({len(ER)} TFs with ChIP)", LC, ER, 1000, 5000, 100)
report(f"our Stage 1 links, same {len(ER)} TFs", L[ER], ER, 1000, 5000, 100)
for nm, T in TL:
    for lab, Lm in (("bulk ChIP", LC), ("ours", L[ER])):
        C = Lm.astype(np.int32) @ T[ER].T.astype(np.int32); nl = Lm.sum(1)
        for k in range(len(ER)):
            po = C[k, k] / max(nl[k], 1); pr = np.mean([C[j, k] / nl[j] for j in range(len(ER)) if j != k and nl[j]]); EI.append({"TF": TFS[ER[k]], "benchmark": nm, "link source": lab, "links": int(nl[k]), "in both": int(C[k, k]), "precision own list %": 100 * po, "mean precision of the other ChIP TFs' lists %": 100 * pr, "own / others": po / pr if pr else np.nan})
EI = pd.DataFrame(EI)
# C residual label
ZF = np.load(f"{R}/m67_fc_cutoff_distribution/out/noise_z.npz", allow_pickle=True); assert list(ZF["tfs"].astype(str)) == TFS; ZF = np.nan_to_num(ZF["z_full"].astype(float))
def resid(Zm):
    X = np.where(OK, Zm, np.nan); med = np.nanmedian(X, 0); mad = 1.4826 * np.nanmedian(np.abs(X - med), 0); mad[mad <= 0] = np.nan; r = (X - med) / mad; r[~OK] = np.nan; return np.abs(r)
def labs(Ar):
    f = np.isfinite(Ar); a = np.where(f, Ar, -1); o = np.argsort(-a, axis=None, kind="stable")[:63954]; top = np.zeros(a.size, bool); top[o] = True
    return {"|r| >= 2": f & (a >= 2), "top 63,954 pairs by |r|": top.reshape(a.shape) & f}, f
def s1row(T, f, src):
    nl = int((L & f).sum()); nt = int(T.sum()); ib = int((L & T).sum()); npair = int(f.sum()); br = 100 * nt / npair; pr = 100 * ib / nl
    return {"calls": src, "pairs": npair, "targets": nt, "base rate %": br, "linked pairs": nl, "in both": ib, "precision %": pr, "recall %": 100 * ib / nt, "share linked %": 100 * nl / npair, "precision / base rate": pr / br,
            "genes that are targets of >= half of their TFs": int(((T.sum(0) >= 0.5 * OK.sum(0)) & (OK.sum(0) > 0)).sum()), "median targets per TF": float(np.median(T.sum(1)))}
AR = resid(Zr); RL, RF = labs(AR); RC = [dict(label="|z| >= 2 (benchmark, reference)", **s1row(T2, OK, "real"))]
NZ = [labs(resid(ZF[d])) for d in range(len(ZF))]
for nm in RL:
    RC.append(dict(label=f"residual {nm}", **s1row(RL[nm], RF, "real")))
    nr = pd.DataFrame([s1row(NZ[d][0][nm], NZ[d][1], f"control draw {d + 1}") for d in range(len(NZ))])
    for d in range(len(nr)): RC.append(dict(label=f"residual {nm}", **nr.iloc[d].to_dict()))
    RC.append(dict(label=f"residual {nm}", calls="control draws, mean of 10", **nr.drop(columns="calls").mean().to_dict()))
    RC.append(dict(label=f"residual {nm}", calls="control draws, max of 10", **nr.drop(columns="calls").max().to_dict()))
RC = pd.DataFrame(RC)
# F gene-level model
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); assert list(F["tfs"].astype(str)) == TFS and list(F["genes"].astype(str)) == list(UG)
DV = F["tf_set"].astype(str) == "development"; TS = F["tf_set"].astype(str) == "heldout"; n1 = int(L[DV].sum()); print("dev Stage 1 list size", n1, flush=True)
def spear(M, idx):
    cm = OK[idx].all(0) & np.isfinite(M[idx]).all(0); X = np.vstack([rankdata(M[i, cm]) for i in idx]); c = np.corrcoef(X); u = c[np.triu_indices(len(idx), 1)]; return len(u), int(cm.sum()), np.median(u), u.min(), u.max(), np.percentile(u, 25), np.percentile(u, 75)
FS, FP = [], []
DLAB = {"|z| >= 2 (benchmark)": T2, "residual |r| >= 2": RL["|r| >= 2"], "residual top 63,954 by |r|": RL["top 63,954 pairs by |r|"]}
DOK = OK & DV[:, None]
def keep(Sm):
    a = np.where(DOK & np.isfinite(Sm), Sm, -np.inf); o = np.argsort(-a, axis=None, kind="stable")[:n1]; K = np.zeros(a.size, bool); K[o] = True; return K.reshape(a.shape) & DOK
for nm, Lm in (("Stage 1 list (dev)", L & DOK),) + tuple((f"{r} {m}", None) for r in ("ABC", "ABC_R_X", "R_X") for m in ("lgb", "enet")):
    if Lm is None:
        P = np.load(f"{R}/m64_stage2_ml/out/pred_allpairs_{nm.replace(' ', '_')}.npz"); Sd = np.full(OK.shape, np.nan); St = np.full(OK.shape, np.nan); Sd[P["ti"], P["gj"]] = P["dev_main"]; St[P["ti"], P["gj"]] = P["test"]
        for sn, Sm, idx in (("dev (cross-validated)", Sd, np.flatnonzero(DV)), ("test (existing predictions)", St, np.flatnonzero(TS))):
            k_, g_, md, mn, mx, q1, q3 = spear(Sm, idx); FS.append({"scores": nm, "TFs": sn, "TF pairs": k_, "genes": g_, "median Spearman between TFs": md, "25 %": q1, "75 %": q3, "min": mn, "max": mx})
        Lm = keep(Sd)
    for ln, T in DLAB.items():
        Td = T & DOK; ib = int((Lm & Td).sum()); FP.append({"scores": nm, "label (dev TFs only)": ln, "kept pairs": int(Lm.sum()), "targets": int(Td.sum()), "in both": ib, "precision %": 100 * ib / Lm.sum(), "recall %": 100 * ib / Td.sum(), "base rate %": 100 * Td.sum() / DOK.sum(), "precision / base rate": (ib / Lm.sum()) / (Td.sum() / DOK.sum())})
for sn, idx in (("dev", np.flatnonzero(DV)), ("test", np.flatnonzero(TS))):
    k_, g_, md, mn, mx, q1, q3 = spear(np.where(OK, AZr, np.nan), idx); FS.append({"scores": "benchmark |z| itself (reference)", "TFs": sn, "TF pairs": k_, "genes": g_, "median Spearman between TFs": md, "25 %": q1, "75 %": q3, "min": mn, "max": mx})
    k_, g_, md, mn, mx, q1, q3 = spear(np.where(OK, AR, np.nan), idx); FS.append({"scores": "residual |r| (reference)", "TFs": sn, "TF pairs": k_, "genes": g_, "median Spearman between TFs": md, "25 %": q1, "75 %": q3, "min": mn, "max": mx})
FS = pd.DataFrame(FS); FP = pd.DataFrame(FP)
RA = pd.DataFrame(RA); RB = pd.DataFrame(RB)
# declared readings on the main set
g = lambda st, nk: RB[(RB["link set"] == "Stage 1 links, all 63 TFs") & (RB.statistic == st) & RB.null.str.startswith(nk)].iloc[0]
b2m = g("in both |z| >= 2", "B2"); am = RA[(RA["link set"] == "Stage 1 links, all 63 TFs") & (RA.benchmark == "|z| >= 2")].iloc[0]
eff = b2m["observed / null mean"]; size = "small" if eff < 1.05 else ("modest" if eff <= 1.20 else "clear")
if b2m["empirical p (one-sided, >=)"] < 0.01 and am["CMH OR 2.5 %"] > 1: verdict = "TF-specific signal"
elif b2m["empirical p (one-sided, >=)"] >= 0.05: verdict = "no TF-specific signal"
else: verdict = "weak / inconclusive"
cr = RC[RC.label == "residual |r| >= 2"]; c_ok = cr[cr.calls == "real"]["precision / base rate"].iloc[0] > cr[cr.calls.str.startswith("control draw ")]["precision / base rate"].max()
README = [f"Declared reading (SPEC): {verdict}; effect size observed / B2 null mean = {eff:.3f} ({size}); B2 p = {b2m['empirical p (one-sided, >=)']:.4f}; CMH OR {am['CMH OR (stratified by gene)']:.3f} ({am['CMH OR 2.5 %']:.3f}-{am['CMH OR 97.5 %']:.3f}).",
          f"C: Stage 1 precision / base rate on residual |r| >= 2 above every control draw: {c_ok}.", "Side check only: the benchmark stays |z| >= 2; nothing in Stage 1 / Stage 2 changes. Test TFs not scored on the residual label.",
          "A: genes linked to >= 1 testable TF and not all; CMH OR stratified by gene; gene bootstrap 1,000. B1: 1,000 random derangements of whole lists. B2: curveball swaps keeping TF list sizes and gene link counts (main: burn-in 20,000, 1,000 samples 300 trades apart; D: 10,000 / 200 / 200; E: 5,000 / 1,000 / 100). Seed 20261211.",
          "C: r = (z - gene median over the 63 knockdowns) / (1.4826 x gene MAD); control rows: same inside each of the 10 control-cell z draws (m67 noise_z.npz).",
          "F: m64 z2-label all-pairs predictions; dev cross-validated (TF x chromosome folds); kept = top pooled dev pairs at the dev Stage 1 list size."]
print("\n".join(README), flush=True)
pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 500)
for nm, df in (("A", RA), ("B", RB), ("C", RC), ("D_per_TF", PT), ("E", EI), ("F_spearman", FS), ("F_residual", FP)): print("=====", nm); print(df.round(4).to_string(index=False), flush=True)
with pd.ExcelWriter(f"{OUT}/" + ("quick_test.xlsx" if QK else "tf_specific_response.xlsx")) as w:
    pd.DataFrame({"note": README}).to_excel(w, sheet_name="README", index=False); RA.to_excel(w, sheet_name="A_within_gene", index=False); RB.to_excel(w, sheet_name="B_D_E_shuffles", index=False); RC.to_excel(w, sheet_name="C_residual_label", index=False)
    PT.to_excel(w, sheet_name="D_per_TF", index=False); EI.to_excel(w, sheet_name="E_bulk_chip", index=False); FS.to_excel(w, sheet_name="F_between_TF_spearman", index=False); FP.to_excel(w, sheet_name="F_residual_precision", index=False)
print("done", flush=True)
