# m70 Amendment 1 (SPEC.md): target-rule cutoff sweep. Report only.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, textwrap
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; TFS = list(TFS); NT = len(TFS)
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = f"{R}/m70_before_after_z2"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
UPC, DNC, GRY, INK = "#C8553D", "#3B6FB6", "#9A9A9A", "#1A1A1A"
KD_, NC_ = {}, {}
for k, u in enumerate(u_):
    t = AL.get(u.split("|")[0], u.split("|")[0]); a = np.full(NGn, np.nan); b = np.full(NGn, np.nan); a[mc] = FU["kd_cp10k"][k][ci]; b[mc] = FU["ntc_cp10k"][k][ci]; KD_.setdefault(t, []).append(a); NC_.setdefault(t, []).append(b)
KD = np.vstack([np.mean(KD_[t], 0) for t in TFS]); NC = np.vstack([np.mean(NC_[t], 0) for t in TFS]); assert np.isfinite(KD[OK]).all() and np.isfinite(NC[OK]).all()
Zr = np.nan_to_num(Z); Zr[~OK] = 0; UP = OK & (Zr >= 2); DN = OK & (Zr <= -2); assert int((UP | DN).sum()) == 63954
L = CUR & OK; WL = np.flatnonzero(L.sum(1) > 0); assert len(WL) == 56
prec = (L & (UP | DN)).sum(1) / np.maximum(L.sum(1), 1) * 100; med = np.median(prec[WL]); MEDTF = TFS[sorted(WL, key=lambda i: (abs(prec[i] - med), TFS[i]))[0]]
EX = ["NRF1", "E4F1", "DNMT1", "CTCF", "HOXB8", MEDTF]; print("median-precision TF", MEDTF, round(med, 3), flush=True)
ND = 1000
def draw(rng, need, pools_by_dec):
    used = set(); out = []
    avail = {d: list(rng.permutation(p)) for d, p in pools_by_dec.items()}
    for d, c in need.items():
        got = 0; k = 0
        while got < c:
            for dd in ([d] if k == 0 else [d - k, d + k]):
                while got < c and avail.get(dd):
                    out.append(avail[dd].pop()); got += 1
            k += 1
            if k > 10: break
    return np.array(out, int)

QK = os.environ.get("M70S_QUICK") == "1"; ND = 20 if QK else 1000
if QK: O = f"{O}/quick"; PL = f"{PL}/quick"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
AZ = np.abs(Zr); NP_ = int(OK.sum())
def topmask(A, n):
    M = np.zeros(A.shape, bool)
    for i in range(A.shape[0]):
        ok = np.flatnonzero(OK[i]); M[i, ok[np.argsort(-A[i, ok], kind="stable")[:n]]] = True
    return M
RULES = [(f"|z| >= {c:g}", (lambda c: lambda Zm: OK & (np.abs(Zm) >= c))(c)) for c in (2, 2.5, 3, 4, 5)] + [(f"top {n} per TF by |z|", (lambda n: lambda Zm: topmask(np.abs(Zm), n))(n)) for n in (100, 300)]
TR = {nm: f(Zr) for nm, f in RULES}; assert int(TR["|z| >= 2"].sum()) == 63954
# 1. counts, chance, repeat
NZ_ = np.load(f"{R}/m67_fc_cutoff_distribution/out/noise_z.npz"); assert (NZ_["tfs"].astype(str) == np.asarray(TFS)).all(); ZF = np.nan_to_num(NZ_["z_full"].astype(float)); ZH = np.nan_to_num(NZ_["z_halves"].astype(float))
H = np.load(f"{R}/m66_abc_diagnosis_fc50/out/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(np.asarray(UG)).values.astype(int)
grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
NS = H["z_a"].shape[1]; comb = lambda X, s_: np.nan_to_num(np.vstack([X[grp[t], s_][:, gx].mean(0) for t in TFS]))
KZ = [(comb(H["z_a"], s_), comb(H["z_b"], s_)) for s_ in range(NS)]; ZHp = [(ZH[r, 0], ZH[r, 1]) for r in range(ZH.shape[0])]; nok = OK.sum(1)
def repeat(pairs, f):
    rep, ex = [], []
    for a, b in pairs:
        A_, B_ = f(a) & OK, f(b) & OK; na, nb = A_.sum(1), B_.sum(1); rep.append(100 * (A_ & B_).sum() / max(na.sum(), 1)); ex.append(100 * (na * nb / nok).sum() / max(na.sum(), 1))
    return np.mean(rep) / np.mean(ex)
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); assert list(F["tfs"].astype(str)) == TFS
TS_ = F["tf_set"].astype(str); DV = np.flatnonzero(TS_ == "development"); HO = np.flatnonzero(TS_ == "heldout"); assert len(DV) == 43 and len(HO) == 20
def s1(Lm, T, rows):
    O_ = OK[rows]; Lm = Lm[rows] & O_; T = T[rows] & O_; nl, nt, ib, npair = int(Lm.sum()), int(T.sum()), int((Lm & T).sum()), int(O_.sum())
    pr = 100 * ib / max(nl, 1); br = 100 * nt / npair
    return {"in both": ib, "precision %": pr, "recall %": 100 * ib / max(nt, 1), "base rate %": br, "share linked %": 100 * nl / npair, "precision / base rate": pr / br if br else np.nan}
SUM = []
for nm, f in RULES:
    T = TR[nm]; ct = np.mean([(f(ZF[r]) & OK).sum() for r in range(len(ZF))])
    row = {"rule": nm, "targets": int(T.sum()), "median targets per TF": float(np.median(T.sum(1))), "TFs with >= 50 targets": int((T.sum(1) >= 50).sum()), "chance targets (mean of 10 control draws)": ct,
           "real / chance": T.sum() / ct if ct else np.nan, "split-half repeat ratio (knockdown halves)": repeat(KZ, f), "split-half repeat ratio (control halves)": repeat(ZHp, f)}
    for lab, rows in (("all 63", np.arange(NT)), ("dev 43", DV), ("test 20", HO)):
        for k, v in s1(L, T, rows).items(): row[f"Stage 1 {lab}: {k}"] = v
    SUM.append(row); print(nm, "counts done", flush=True)
# 3. linked vs random, schemes a and b (draws shared across rules)
LC_ALL = L.sum(0)
def lbin(c): return np.digitize(c, [1, 3, 6, 11, 21])
def draw2(rng, need, pools):
    avail = {k: list(rng.permutation(p)) for k, p in pools.items()}; keys = list(pools); out = []
    for (b0, d0), c in need.items():
        got = 0
        for kk in sorted(keys, key=lambda k: (abs(k[1] - d0) + abs(k[0] - b0), abs(k[0] - b0), k)):
            while got < c and avail[kk]: out.append(avail[kk].pop()); got += 1
            if got >= c: break
    return np.array(out, int)
PT = []; AGG = {sc: {nm: [] for nm, _ in RULES} for sc in "ab"}
for i in WL:
    rng = np.random.default_rng(20261211 + int(i)); ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(L[i]); nl = np.setdiff1d(ok, lk)
    dec = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values; dg = np.full(NGn, -1); dg[ok] = dec
    sub = len(lk) > len(nl); lks = np.sort(rng.choice(lk, len(nl), replace=False)) if sub else lk
    need = pd.Series(dg[lks]).value_counts().sort_index(); pools = {d: nl[dg[nl] == d] for d in range(10)}
    GA = [draw(rng, need.to_dict(), pools) for _ in range(ND)]
    oc = lbin(LC_ALL - L[i]); rng2 = np.random.default_rng(20262211 + int(i))
    need2 = pd.Series(list(zip(oc[lks], dg[lks]))).value_counts().to_dict(); pools2 = {}
    for g in nl: pools2.setdefault((int(oc[g]), int(dg[g])), []).append(g)
    pools2 = {k: np.array(v) for k, v in pools2.items()}
    GB = [draw2(rng2, need2, pools2) for _ in range(ND)]
    for g in GA + GB: assert len(g) == len(lks) and len(np.unique(g)) == len(g)
    for nm, _ in RULES:
        T = TR[nm][i]; sl = 100 * T[lks].mean()
        for sc, G in (("a", GA), ("b", GB)):
            sh = np.array([100 * T[g].mean() for g in G]); md = np.median(sh)
            r = {"rule": nm, "matching": "expression decile" if sc == "a" else "expression decile x link-count bin", "TF": TFS[i], "n per panel": len(lks), "linked list subsampled": sub, "linked share %": sl, "random median %": md,
                 "random min %": sh.min(), "random max %": sh.max(), "linked / random median": sl / md if md else np.nan, "empirical p (random >= linked)": np.nan if sub else (1 + (sh >= sl).sum()) / (1 + ND)}
            PT.append(r); AGG[sc][nm].append(r)
    print(TFS[i], flush=True)
PT = pd.DataFrame(PT)
for row in SUM:
    nm = row["rule"]
    for sc, lab in (("a", "expression-matched"), ("b", "expression x link-count matched")):
        d = pd.DataFrame(AGG[sc][nm]); n = d["n per panel"]
        row[f"{lab}: TFs linked higher"] = int((d["linked share %"] > d["random median %"]).sum()); row[f"{lab}: TFs linked lower"] = int((d["linked share %"] < d["random median %"]).sum())
        row[f"{lab}: testable TFs with p < 0.05"] = int((d["empirical p (random >= linked)"] < 0.05).sum()); row[f"{lab}: testable TFs"] = int((~d["linked list subsampled"]).sum())
        row[f"{lab}: pooled ratio"] = (d["linked share %"] * n).sum() / (d["random median %"] * n).sum()
# 4 / 5. B2 swaps, all rules from one chain per link set
def b2(Lm, rows, ns, burn, thin, seed=20261211):
    if QK: ns, burn, thin = 5, 50, 5
    rng = np.random.default_rng(seed); k = len(rows); S = [np.flatnonzero(Lm[j]) for j in range(k)]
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
        res.append({nm: int((M & TR[nm][rows]).sum()) for nm, _ in RULES})
    return pd.DataFrame(res)
def b2rows(lab, Lm, rows, ns, burn, thin):
    nb = b2(Lm, rows, ns, burn, thin); out = {}
    for nm, _ in RULES:
        obs = int((Lm & TR[nm][rows]).sum()); nu = nb[nm].values.astype(float)
        out[nm] = {f"B2 {lab}: in both": obs, f"B2 {lab}: null mean": nu.mean(), f"B2 {lab}: ratio": obs / nu.mean() if nu.mean() else np.nan, f"B2 {lab}: p": (1 + (nu >= obs).sum()) / (1 + len(nu))}
    print("B2", lab, "done", flush=True); return out
ALLR = np.arange(NT)
BA = b2rows("all links", L, ALLR, 1000, 20000, 300); BP = b2rows("own-promoter links", L & PROM, ALLR, 1000, 10000, 200)
D = "/work/users/d/y/dyy12/XuLab/data"
REF = {"CTCF": "CTCF_HEK293T_GSE103651_peaks.bed", "ZNF282": "ZNF282_HEK293_peaks.bed", "MAZ": "MAZ_HEK293_peaks.bed", "ZIC2": "ZIC2_HEK293_peaks.bed", "ZNF777": "ZNF777_HEK293_peaks.bed", "ZBTB7A": "ZBTB7A_HEK293_peaks.bed", "SETDB1": "SETDB1_HEK293_peaks.bed"}
ER = np.array([TFS.index(t) for t in REF if t in TFS]); LCH = np.zeros((len(ER), NGn), bool)
for k, i in enumerate(ER):
    P = pd.read_csv(f"{D}/{REF[TFS[i]]}", sep="\t", header=None, usecols=[0, 1, 9], names=["c", "s", "off"]); c5, p5 = P.c.values.astype(str), (P.s + P.off).values; A_, _ = rule_abc(c5, p5); LCH[k] = (A_ | window(c5, p5, 10000)) & OK[i]
BC = b2rows("bulk ChIP 7 TFs", LCH, ER, 1000, 5000, 100); BO = b2rows("ours same 7 TFs", L[ER], ER, 1000, 5000, 100)
CH = []
for row in SUM:
    nm = row["rule"]
    for X in (BA, BP): row.update(X[nm])
    c = {"rule": nm}
    for lab, Lm in (("bulk ChIP links", LCH), ("our links", L[ER])):
        Lf = np.zeros_like(L); Lf[ER] = Lm
        for k, v in s1(Lf, TR[nm], ER).items(): c[f"{lab} (7 TFs): {k}"] = v
    c.update(BC[nm]); c.update(BO[nm]); CH.append(c)
SUM = pd.DataFrame(SUM); CH = pd.DataFrame(CH)
NOTES = ["m70 Amendment 1 (SPEC.md). Report only; benchmark unchanged (|z| >= 2).", "Top-N rules: real / chance is 1 by construction (fixed count per TF).",
         "Scheme a = m70 draws (|z| >= 2 row reproduces m70). Scheme b = expression decile x number of other panel TFs linking the gene (bins 0, 1-2, 3-5, 6-10, 11-20, > 20).",
         "Pooled ratio = sum over the 56 TFs of linked targets / sum of random-median targets (equal n). p not given for the 13 subsampled TFs.",
         "B2: curveball swaps keeping TF list sizes and gene link counts; ratio = observed in both / null mean; one-sided p, 1,000 samples.", f"Development 43 / held-out 20 TF split from m64. Bulk ChIP: {', '.join(TFS[i] for i in ER)}."]
with pd.ExcelWriter(f"{O}/cutoff_sweep.xlsx") as w:
    SUM.to_excel(w, sheet_name="summary", index=False); CH.to_excel(w, sheet_name="bulk_chip", index=False); PT.to_excel(w, sheet_name="per_TF", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
if not QK:
    with pd.ExcelWriter(f"{O}/before_after_z2_counts.xlsx", mode="a", engine="openpyxl", if_sheet_exists="replace") as w:
        SUM.merge(CH, on="rule").to_excel(w, sheet_name="Cutoff_sweep", index=False); PT.to_excel(w, sheet_name="Cutoff_sweep_per_TF", index=False)
# figure
def style(mode):
    rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 4, "ytick.major.size": 4, "legend.fontsize": 12})
    else: plt.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.5})
    return sl
RN = [nm for nm, _ in RULES]; XL = ["≥2", "≥2.5", "≥3", "≥4", "≥5", "top\n100", "top\n300"]
for mode in ("slide", "paper"):
    sl = style(mode); fig, (a0, a1) = plt.subplots(1, 2, figsize=(13.33, 6.0) if sl else (7.1, 3.0), gridspec_kw=dict(wspace=0.3)); fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.27 if sl else 0.3)
    x = np.arange(len(RN))
    for col, lab, mk, c in (("expression-matched: pooled ratio", "Linked / random, expression-matched", "o", UPC), ("expression x link-count matched: pooled ratio", "Linked / random, expression + link count", "s", DNC),
                            ("B2 all links: ratio", "Observed / swapped links (B2)", "^", GRY)):
        a0.plot(x, SUM[col], marker=mk, color=c, lw=1.6 if sl else 0.8, ms=7 if sl else 3, label=lab)
    a0.axhline(1, color=INK, lw=0.8 if sl else 0.4, ls="--", zorder=0); a0.set_xticks(x); a0.set_xticklabels(XL); a0.set_xlabel("Target rule (|z| cutoff or top N per TF)"); a0.set_ylabel("Ratio (1 = no better than random)")
    a0.legend(frameon=False, loc="upper left", fontsize=11 if sl else 5.5); a0.set_title("Pooled over 56 TFs", pad=6)
    d = PT[PT.matching == "expression decile"]; rr = [d[d.rule == nm]["linked / random median"].replace([np.inf], np.nan).dropna().values for nm in RN]
    bp = a1.boxplot(rr, positions=x, widths=0.5, showfliers=False, patch_artist=True)
    for p in bp["boxes"]: p.set(facecolor="white", edgecolor=INK, lw=0.9 if sl else 0.5)
    for k in ("whiskers", "caps", "medians"):
        for p in bp[k]: p.set(color=INK, lw=0.9 if sl else 0.5)
    rng_ = np.random.default_rng(0)
    for k, v in enumerate(rr): a1.scatter(k + rng_.uniform(-0.15, 0.15, len(v)), v, s=14 if sl else 3, color=UPC, alpha=0.6, lw=0, zorder=3)
    a1.axhline(1, color=INK, lw=0.8 if sl else 0.4, ls="--", zorder=0); a1.set_xticks(x); a1.set_xticklabels(XL); a1.set_xlabel("Target rule (|z| cutoff or top N per TF)"); a1.set_ylabel("Linked / random share, per TF"); a1.set_title("Per TF (expression-matched)", pad=6)
    hi = [int(SUM.loc[SUM.rule == nm, "expression-matched: TFs linked higher"].iloc[0]) for nm in RN]; lo = [int(SUM.loc[SUM.rule == nm, "expression-matched: TFs linked lower"].iloc[0]) for nm in RN]
    note = "Linked = Stage 1 linked genes; random = equal number of unlinked genes matched on control expression (1,000 draws, median). TFs linked higher / lower: " + "; ".join(f"{l.replace(chr(10), ' ')} {h}/{w}" for l, h, w in zip(XL, hi, lo)) + "."
    fig.text(0.07, 0.02, textwrap.fill(note, 150 if sl else 140), fontsize=11 if sl else 5.5, color="#4D4D4D", va="bottom")
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/linked_vs_random_by_z_cutoff_{mode}.{ext}", dpi=200 if sl else 600)
    plt.close(fig)
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 80); pd.set_option("display.max_colwidth", 60)
print(SUM.round(4).T.to_string()); print(CH.round(4).T.to_string())
print(PT[(PT.rule == "|z| >= 3")].round(3).to_string(index=False)); print("done", flush=True)
