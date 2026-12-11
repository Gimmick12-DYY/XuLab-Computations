# m72 (SPEC.md): A. ChromHMM class of our linked peaks; B. up / down by class with three references; features for C. Report only.
import sys, os, glob, json, gzip; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon, norm
R = "/work/users/d/y/dyy12/XuLab/regulatome"; X = "/work/users/d/y/dyy12/XuLab"; s = open(f"{R}/m48_stage1_top10k/m48_tables.py").read(); exec(s[:s.index("VERS = {")])  # TFS, UG, gi, Z, OK, AZ, ex, elem_of, TB, Le, Lg, Ls, NB, V, BROAD
B = f"{R}/m72_chromhmm_direction"; O = f"{B}/out"; os.makedirs(O, exist_ok=True); NT = len(TFS); NGn = len(UG)
F64 = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); assert list(F64["tfs"].astype(str)) == list(TFS); FA = F64["FA"]; LINK = (FA[:, :, 0] > 0) & OK; assert int(LINK.sum()) == 183470
SET = F64["tf_set"].astype(str); Zf = np.nan_to_num(Z)
CL = ["P", "E", "R", "O"]; GROUP = {"EnhA1": 1, "EnhA2": 1, "EnhG1": 1, "EnhG2": 1, "EnhWk": 1, "EnhBiv": 1, "ReprPC": 2, "ReprPCWk": 2, "Het": 2, "ZNF/Rpts": 2}
# RefSeq Select TSS (Figure 3 set) and ChromHMM
TSS = {}
for f in glob.glob(f"{X}/figures/Figure3/checks/pair_class_inputs/rs/*.json"):
    v = json.load(open(f))["ncbiRefSeqSelect"]
    if v: TSS[os.path.basename(f)[:-5]] = np.sort([(g["txStart"] if g["strand"] == "+" else g["txEnd"]) for g in v])
H = pd.read_csv(f"{X}/data/HEK293T_chromHMM18.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3], names=["c", "s", "e", "st"])
HS = {c: (g.s.values, g.e.values, g.st.map(lambda x: GROUP.get(x, 3)).values) for c, g in H.sort_values(["c", "s"]).groupby("c")}
def pclass(c, p):
    """class at the summit (main) and Figure 3 +-1 kb rule (E first, then R)."""
    a = np.full(len(p), 3); b = np.full(len(p), 3)
    for ch in np.unique(c):
        m = np.flatnonzero(c == ch); x = p[m]
        isP = np.zeros(len(m), bool)
        if ch in TSS: t = TSS[ch]; i = np.searchsorted(t, x - 1000); isP = (i < len(t)) & (t[np.minimum(i, len(t) - 1)] <= x + 1000)
        if ch in HS:
            st, en, g = HS[ch]; k = np.searchsorted(st, x, side="right") - 1; ok = (k >= 0) & (x < en[np.maximum(k, 0)]); aa = np.full(len(m), 3); aa[ok] = g[k[ok]]
            i0 = np.searchsorted(en, x - 1000, side="right"); i1 = np.searchsorted(st, x + 1000, side="left"); bb = np.full(len(m), 3)
            for j in range(len(m)):
                got = set(g[i0[j]:i1[j]]); bb[j] = 1 if 1 in got else (2 if 2 in got else 3)
        else: aa = np.full(len(m), 3); bb = np.full(len(m), 3)
        aa[isP] = 0; bb[isP] = 0; a[m] = aa; b[m] = bb
    return a, b
# ATAC and H3K27ac at our binding
EL = pd.read_csv(f"{NB}/Neighborhoods/EnhancerList.txt", sep="\t"); acol = [c for c in EL.columns if c.startswith("ATAC.") and c.endswith(".RPM")][0]; EATAC = EL[acol].values.astype(float); EK27 = EL["H3K27ac.RPM"].values.astype(float)
AP = pd.read_csv(f"{X}/data/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz", sep="\t", header=None, usecols=[0, 1, 2, 6], names=["c", "s", "e", "sig"])
APS = {c: (g.s.values, g.e.values, g.sig.values) for c, g in AP.sort_values(["c", "s"]).groupby("c")}
def atac_at(c, p):
    hit = np.zeros(len(p), bool); sg = np.zeros(len(p))
    for ch in np.unique(c):
        if ch not in APS: continue
        st, en, v = APS[ch]; m = np.flatnonzero(c == ch); x = p[m]; k = np.searchsorted(st, x, side="right") - 1
        # overlapping IDR peaks: take max signal among peaks with start <= x < end (scan back a few)
        for j, kk in zip(m, k):
            best = 0.0; q = kk
            while q >= 0 and q > kk - 20:
                if en[q] > p[j]: best = max(best, v[q]); hit[j] = True
                q -= 1
            sg[j] = best
    return hit, sg
LX = pd.read_csv(f"{NB}/Predictions/EnhancerPredictionsFull_threshold0.02_self_promoter.tsv", sep="\t", usecols=["TargetGene", "ABC.Score"]); LX = LX[LX.TargetGene.isin(gi)]; ABCs = LX["ABC.Score"].values.astype(float); assert len(ABCs) == len(Le)
by_el = pd.Series(np.arange(len(Le))).groupby(Le).apply(np.array).to_dict()
CLS = np.full((NT, NGn), -1, np.int8); CLS1K = np.full((NT, NGn), -1, np.int8); NPC = np.zeros((NT, NGn, 4), np.float32); ASH = np.zeros((NT, NGn, 4), np.float32)
FAT = np.zeros((NT, NGn, 7), np.float32); FK = np.zeros((NT, NGn, 2), np.float32); PKC = []
ATN = ["atac_el_max", "atac_el_sum", "n_summits_in_atac", "frac_summits_in_atac", "atac_peak_signal_max", "abc_elements_bound", "atac_el_mean"]; KN = ["k27_el_max", "k27_el_sum"]
for i, t in enumerate(TFS):
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 6, 8, 9], names=["c", "s", "sig", "q", "off"]); P = P[P.q >= -np.log10(0.05)].reset_index(drop=True)
    if not len(P): continue
    c5, p5, sg = P.c.values.astype(str), (P.s + P.off).values, P.sig.values.astype(float); e = elem_of(c5, p5); pc, pc1 = pclass(c5, p5); ah, asg = atac_at(c5, p5)
    PKC.append({"TF": t, "peaks": len(P), **{f"summit {CL[k]}": int((pc == k).sum()) for k in range(4)}, **{f"+-1 kb {CL[k]}": int((pc1 == k).sum()) for k in range(4)}, "summits in ATAC": int(ah.sum())})
    pk, gg = [], []; erow = []  # element-gene rows: (element, gene, abc)
    for el in np.unique(e[e >= 0]):
        rows = by_el.get(el)
        if rows is None: continue
        ks = np.flatnonzero(e == el); g = Lg[rows]
        for k in ks: pk.append(np.full(len(g), k)); gg.append(g)
        erow.append(pd.DataFrame({"el": el, "g": g, "abc": ABCs[rows], "ecls": pc[ks[np.argmax(sg[ks])]]}))
    for ch in np.unique(c5):
        if ch not in TB: continue
        tp, ix = TB[ch]; m = np.flatnonzero(c5 == ch); a = np.searchsorted(tp, p5[m] - 10000); b = np.searchsorted(tp, p5[m] + 10000, side="right")
        for k, aa, bb in zip(m, a, b):
            if bb > aa: pk.append(np.full(bb - aa, k)); gg.append(ix[aa:bb])
    if not pk: assert not LINK[i].any(), t; print(t, len(P), 0, flush=True); continue
    D = pd.DataFrame({"k": np.concatenate(pk), "g": np.concatenate(gg)}).drop_duplicates(); D = D[OK[i, D.g.values]]
    D["sig"] = sg[D.k]; D["cl"] = pc[D.k]; D["cl1"] = pc1[D.k]; D["atac"] = ah[D.k]; D["asg"] = asg[D.k]
    assert set(D.g.unique()) == set(np.flatnonzero(LINK[i])), t
    D = D.sort_values(["g", "sig", "cl"], ascending=[True, False, True]); top = D.drop_duplicates("g")
    CLS[i, top.g.values] = top.cl.values; CLS1K[i, top.g.values] = D.sort_values(["g", "sig", "cl1"], ascending=[True, False, True]).drop_duplicates("g").cl1.values
    cnt = D.groupby(["g", "cl"]).size().unstack(fill_value=0).reindex(columns=range(4), fill_value=0); NPC[i, cnt.index.values] = cnt.values
    ag = D.groupby("g").agg(n=("k", "size"), na=("atac", "sum"), amax=("asg", "max")); FAT[i, ag.index.values, 2] = ag.na.values; FAT[i, ag.index.values, 3] = ag.na.values / ag.n.values; FAT[i, ag.index.values, 4] = ag.amax.values
    if erow:
        E_ = pd.concat(erow); E_ = E_[OK[i, E_.g.values]]
        sh = E_.groupby(["g", "ecls"]).abc.sum().unstack(fill_value=0).reindex(columns=range(4), fill_value=0); ASH[i, sh.index.values] = (sh.values / sh.values.sum(1, keepdims=True))
        E_["at"] = EATAC[E_.el.values]; E_["k27"] = EK27[E_.el.values]; ea = E_.groupby("g").agg(amax=("at", "max"), asum=("at", "sum"), n=("el", "nunique"), amean=("at", "mean"), kmax=("k27", "max"), ksum=("k27", "sum"))
        FAT[i, ea.index.values, 0] = ea.amax.values; FAT[i, ea.index.values, 1] = ea.asum.values; FAT[i, ea.index.values, 5] = ea.n.values; FAT[i, ea.index.values, 6] = ea.amean.values; FK[i, ea.index.values, 0] = ea.kmax.values; FK[i, ea.index.values, 1] = ea.ksum.values
    print(t, len(P), int(LINK[i].sum()), np.bincount(CLS[i][LINK[i]], minlength=4), flush=True)
assert ((CLS >= 0) == LINK).all()
ANYR = LINK & (NPC[:, :, 2] > 0)
FC = np.concatenate([np.stack([(CLS == k) for k in range(4)], -1).astype(np.float32), NPC, ASH, ANYR[:, :, None].astype(np.float32)], -1); FCN = [f"strongest_{c}" for c in CL] + [f"n_peaks_{c}" for c in CL] + [f"abc_share_{c}" for c in CL] + ["any_R"]
np.savez_compressed(f"{O}/m72_features.npz", tfs=np.array(TFS), CLS=CLS, CLS1K=CLS1K, ANYR=ANYR, FC=FC, fc_names=np.array(FCN), FAT=FAT, at_names=np.array(ATN), FK=FK, k_names=np.array(KN))
# ---------------- A tables
BR = np.array([t in BROAD for t in TFS]); GRP = {"all 63": np.ones(NT, bool), f"broad ({BR.sum()})": BR, f"non-broad ({(~BR).sum()})": ~BR, "dev 43": SET == "development", "test 20": SET == "heldout"}
A = pd.DataFrame({"TF": TFS, "set": SET, "broad": BR, "links": LINK.sum(1), **{f"strongest {c}": (CLS == k).sum(1) for k, c in enumerate(CL)}, "any R link": ANYR.sum(1), **{f"+-1 kb rule strongest {c}": (CLS1K == k).sum(1) for k, c in enumerate(CL)}})
A = pd.concat([A, pd.DataFrame([{"TF": "TOTAL", "links": int(LINK.sum()), **{f"strongest {c}": int((CLS == k).sum()) for k, c in enumerate(CL)}, "any R link": int(ANYR.sum()), **{f"+-1 kb rule strongest {c}": int((CLS1K == k).sum()) for k, c in enumerate(CL)}}])])
PK = pd.DataFrame(PKC)
# ---------------- B
dec = np.full((NT, NGn), -1)
for i in range(NT): ok = np.flatnonzero(OK[i]); dec[i, ok] = pd.qcut(pd.Series(ex[ok]).rank(method="first"), 10, labels=False).values
SETS = {**{c: (CLS == k) for k, c in enumerate(CL)}, "any R": ANYR, "no R": LINK & ~ANYR, "all linked": LINK}
CUTS = {"|z| >= 2": 2, "|z| >= 3": 3}
def ud(M, T): return (M & T & (Zf > 0)).sum(1), (M & T & (Zf < 0)).sum(1)
# reference 2: expression-matched random genes
ND = 1000; R2 = {}
for nm, M in SETS.items():
    up = {c: np.zeros((ND, NT)) for c in CUTS}; dn = {c: np.zeros((ND, NT)) for c in CUTS}
    for i in range(NT):
        lk = np.flatnonzero(M[i]); 
        if not len(lk): continue
        rng = np.random.default_rng(20261211 + i); nl = np.flatnonzero(OK[i] & ~LINK[i]); need = np.bincount(dec[i, lk], minlength=10); pools = [nl[dec[i, nl] == d] for d in range(10)]
        for dd in range(ND):
            G = np.concatenate([rng.choice(pools[d], need[d], replace=need[d] > len(pools[d])) for d in range(10) if need[d] and len(pools[d])])
            for c, v in CUTS.items(): r = G[AZ[i, G] >= v]; up[c][dd, i] = (Zf[i, r] > 0).sum(); dn[c][dd, i] = (Zf[i, r] < 0).sum()
    R2[nm] = (up, dn); print("ref2", nm, flush=True)
# reference 3: swap within the set
def b2(Lm, ns=200, burn=10000, thin=200, seed=20261211):
    rng = np.random.default_rng(seed); S = [np.flatnonzero(Lm[j]) for j in range(NT)]; nz = [j for j in range(NT) if len(S[j])]
    def trade():
        a, b = rng.choice(nz, 2, replace=False); A_, B_ = S[a], S[b]; ao = np.setdiff1d(A_, B_, assume_unique=True); bo = np.setdiff1d(B_, A_, assume_unique=True)
        if not len(ao) or not len(bo): return
        ab = np.intersect1d(A_, B_, assume_unique=True); pool = np.concatenate([ao, bo]); rng.shuffle(pool); S[a] = np.sort(np.concatenate([ab, pool[:len(ao)]])); S[b] = np.sort(np.concatenate([ab, pool[len(ao):]]))
    for _ in range(burn): trade()
    out = {c: ([], []) for c in CUTS}
    for _ in range(ns):
        for _ in range(thin): trade()
        Mm = np.zeros((NT, NGn), bool)
        for j in range(NT): Mm[j, S[j]] = True
        assert (Mm.sum(1) == Lm.sum(1)).all() and (Mm.sum(0) == Lm.sum(0)).all()
        Mm &= OK
        for c, v in CUTS.items(): u, d = ud(Mm, OK & (AZ >= v)); out[c][0].append(u); out[c][1].append(d)
    return {c: (np.array(a), np.array(b)) for c, (a, b) in out.items()}
R3 = {nm: b2(M) for nm, M in SETS.items() if nm != "all linked"}; print("ref3 done", flush=True)
q = lambda a: (np.median(a), np.percentile(a, 2.5), np.percentile(a, 97.5))
PO, PT = [], []
for c, v in CUTS.items():
    T = OK & (AZ >= v)
    uu, dd = ud(OK & ~LINK, T)
    for gname, gm in GRP.items():
        ru, rd = uu[gm].sum(), dd[gm].sum()
        for nm, M in SETS.items():
            u, d = ud(M, T); U, D = u[gm].sum(), d[gm].sum(); row = {"cutoff": c, "TF group": gname, "class": nm, "linked up": int(U), "linked down": int(D), "linked up share %": 100 * U / max(U + D, 1),
                   "ref1 unlinked up": int(ru), "ref1 unlinked down": int(rd), "ref1 up share %": 100 * ru / max(ru + rd, 1)}
            a2u, a2d = R2[nm][0][c][:, gm].sum(1), R2[nm][1][c][:, gm].sum(1); sh = 100 * a2u / np.maximum(a2u + a2d, 1); m_, lo, hi = q(sh)
            row.update({"ref2 random up (median)": float(np.median(a2u)), "ref2 random down (median)": float(np.median(a2d)), "ref2 up share % median": m_, "ref2 2.5 %": lo, "ref2 97.5 %": hi})
            if nm in R3:
                a3u, a3d = R3[nm][c][0][:, gm].sum(1), R3[nm][c][1][:, gm].sum(1); sh3 = 100 * a3u / np.maximum(a3u + a3d, 1); m3, l3, h3 = q(sh3)
                row.update({"ref3 swap up (mean)": float(a3u.mean()), "ref3 swap down (mean)": float(a3d.mean()), "ref3 up share % median": m3, "ref3 2.5 %": l3, "ref3 97.5 %": h3})
            PO.append(row)
    for i, t in enumerate(TFS):
        r = {"cutoff": c, "TF": t, "set": SET[i], "broad": BR[i], "unlinked up": int(uu[i]), "unlinked down": int(dd[i])}
        for nm, M in SETS.items():
            u, d = ud(M[i:i + 1], T[i:i + 1]); r[f"{nm} up"] = int(u[0]); r[f"{nm} down"] = int(d[0])
            a2u, a2d = R2[nm][0][c][:, i], R2[nm][1][c][:, i]; r[f"{nm} random up share % median"] = float(np.median(100 * a2u / np.maximum(a2u + a2d, 1))) if (a2u + a2d).sum() else np.nan
        PT.append(r)
PO = pd.DataFrame(PO); PT = pd.DataFrame(PT)
# tests
def mh(a, b, c, d):
    n = a + b + c + d; k = n > 0; a, b, c, d, n = a[k], b[k], c[k], d[k], n[k]; R_ = (a * d / n); S_ = (b * c / n)
    if S_.sum() == 0 or R_.sum() == 0: return np.nan, np.nan, np.nan
    orr = R_.sum() / S_.sum(); P_ = (a + d) / n; Q_ = (b + c) / n
    var = (P_ * R_).sum() / (2 * R_.sum() ** 2) + ((P_ * S_).sum() + (Q_ * R_).sum()) / (2 * R_.sum() * S_.sum()) + (Q_ * S_).sum() / (2 * S_.sum() ** 2); se = np.sqrt(var)
    return orr, np.exp(np.log(orr) - 1.96 * se), np.exp(np.log(orr) + 1.96 * se)
TS = []
for c, v in CUTS.items():
    T = OK & (AZ >= v)
    for A_, B_ in (("R", "E"), ("R", "P"), ("any R", "no R"), ("E", "P")):
        ua, da = ud(SETS[A_], T); ub, db = ud(SETS[B_], T)
        for gname, gm in GRP.items():
            sel = gm & ((ua + da) >= 5) & ((ub + db) >= 5); diff = (ua / np.maximum(ua + da, 1) - ub / np.maximum(ub + db, 1))[sel]
            wp = wilcoxon(diff).pvalue if sel.sum() >= 5 and np.any(diff != 0) else np.nan
            orr, lo, hi = mh(ua[gm].astype(float), da[gm].astype(float), ub[gm].astype(float), db[gm].astype(float))
            obs = 100 * (ua[gm].sum() / max(ua[gm].sum() + da[gm].sum(), 1) - ub[gm].sum() / max(ub[gm].sum() + db[gm].sum(), 1))
            row = {"cutoff": c, "comparison": f"{A_} vs {B_}", "TF group": gname, f"{A_} up": int(ua[gm].sum()), f"{A_} down": int(da[gm].sum()), f"{B_} up": int(ub[gm].sum()), f"{B_} down": int(db[gm].sum()),
                   "pooled up share difference (points)": obs, "TFs with >= 5 responders in both": int(sel.sum()), "TFs with higher up share in first": int((diff > 0).sum()), "median per-TF difference (points)": float(np.median(diff) * 100) if sel.sum() else np.nan,
                   "Wilcoxon p": wp, "MH odds ratio (up, first vs second)": orr, "MH 95 % CI low": lo, "MH 95 % CI high": hi}
            if A_ in R3 and B_ in R3:
                au, ad = R3[A_][c][0][:, gm], R3[A_][c][1][:, gm]; bu, bd = R3[B_][c][0][:, gm], R3[B_][c][1][:, gm]
                nd = 100 * (au.sum(1) / np.maximum(au.sum(1) + ad.sum(1), 1) - bu.sum(1) / np.maximum(bu.sum(1) + bd.sum(1), 1)); nor = np.array([mh(au[s_].astype(float), ad[s_].astype(float), bu[s_].astype(float), bd[s_].astype(float))[0] for s_ in range(len(au))])
                row.update({"swap difference median": float(np.median(nd)), "swap difference 2.5 %": float(np.percentile(nd, 2.5)), "swap difference 97.5 %": float(np.percentile(nd, 97.5)), "swap p (difference >= observed)": (1 + (nd >= obs).sum()) / (1 + len(nd)),
                            "swap MH OR median": float(np.nanmedian(nor)), "swap p (MH OR >= observed)": (1 + (nor >= orr).sum()) / (1 + len(nor))})
            TS.append(row)
TS = pd.DataFrame(TS)
NOTES = ["m72 (SPEC.md). Class of a peak: P = RefSeq Select TSS within +-1 kb of the summit; else ChromHMM state at the summit: E = EnhA1/A2/G1/G2/Wk/Biv, R = ReprPC/ReprPCWk/Het/ZNF-Rpts, O = rest or none. Link class = class of the strongest linked peak (max signalValue).",
         "Up share = up / (up + down) among responders (|z| >= cutoff). Ref1 = the TF's unlinked responders. Ref2 = expression-decile-matched unlinked genes, same number as linked genes of the class, 1,000 draws. Ref3 = links of that class curveball-swapped between TFs (TF list sizes and gene link counts within the class kept), 200 samples.",
         "Tests: per-TF Wilcoxon on up-share differences (TFs with >= 5 responders in both classes); Mantel-Haenszel OR with TFs as strata (Robins-Breslow-Greenland CI); swap p = share of swap samples with difference / OR >= observed.", f"Broad TFs (m45 grouping) with a knockdown: {', '.join(t for t in TFS if t in BROAD)}."]
with pd.ExcelWriter(f"{O}/m72_AB.xlsx") as w:
    A.to_excel(w, sheet_name="class_counts", index=False); PK.to_excel(w, sheet_name="class_counts_peaks", index=False); PO.to_excel(w, sheet_name="direction_pooled", index=False); PT.to_excel(w, sheet_name="direction_per_TF", index=False); TS.to_excel(w, sheet_name="direction_tests", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 60); pd.set_option("display.max_rows", 500)
print(A.to_string(index=False)); print(PO.round(2).to_string(index=False)); print(TS.round(3).to_string(index=False)); print("done", flush=True)
