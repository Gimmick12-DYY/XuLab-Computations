# m67 Amendment 7: why so few 2-fold changes. "stream" (snapatac2 env, raw counts) then "finish" (cobinding env).
import glob, os, sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, scipy.sparse as sp
FIN = "finish" in sys.argv
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470; TFS = list(TFS); NT = len(TFS)
B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"; PL = f"{B}/plots"
units = FU["units"].astype(str); ND = 10
if not FIN:
    import pyarrow.parquet as pq
    A = "/work/users/d/y/dyy12/XuLab/data/x_atlas_orion"; M23 = f"{R}/m23_sgrna_top25/out/matrices"
    gm = pd.read_parquet(f"{A}/hf_sample/gene_metadata.parquet"); G = int(gm.gene_token_id.max()) + 1; sym = np.array(["."] * G, dtype=object); sym[gm.gene_token_id.values] = gm.gene_name.values
    gs = pd.read_csv(f"{R}/phase1/guide_stats.tsv", sep="\t"); dual = set(gs[gs.n_guide_pairs == 2].gene_symbol)
    fs = sorted(glob.glob(f"{A}/panel_ntc_cells/*.parquet"))
    CS = pd.read_csv(f"{M23}/cell_selection.tsv.gz", sep="\t"); CS = CS[CS.top25_own]; sel = {(int(g), b): (t, gt) for g, b, t, gt in zip(CS.gem, CS.cell_barcode, CS.gene_target, CS.guide_target)}
    Ca = pd.read_csv(f"{A}/HEK293T_filtered_guide_calls_per_cell.csv.gz", usecols=["cell_barcode", "num_umis"]); sgu = pd.Series(Ca.num_umis.astype(str).str.split("|").map(lambda v: sum(float(x) for x in v)).values, index=Ca.cell_barcode.values); del Ca
    NTCX, NTCR, NTCD, CNT, NN, DET = [], [], [], {}, [], np.zeros(G); KDR, KDD = {}, {}
    for gi, f in enumerate(fs):
        t = pq.read_table(f, columns=["gene_token_id", "gene_expression", "cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]); o = t.select(["cell_barcode", "gene_target", "guide_target", "total_counts", "pass_guide_filter"]).to_pandas()
        sg = sgu.reindex(o.cell_barcode.values).values; ok = (o.pass_guide_filter.values == 1) & np.isfinite(sg); ntc = ok & (o.gene_target.values == "Non-Targeting")
        a = t["gene_token_id"].combine_chunks(); b = t["gene_expression"].combine_chunks(); ptr = a.offsets.to_numpy(); j = a.values.to_numpy()[ptr[0]:ptr[-1]]; x = b.values.to_numpy().astype(np.float32)[ptr[0]:ptr[-1]]; ptr = ptr - ptr[0]
        XA = sp.csr_matrix((x, j.astype(np.int32), ptr.astype(np.int64)), shape=(len(o), G)); tcall = o.total_counts.values.astype(np.float64)
        rows_by_u = {}
        for r in np.flatnonzero(ok & ~ntc):
            k = sel.get((gi, o.cell_barcode.iat[r]))
            if k is None: continue
            u = (k[0], k[1] if k[0] in dual else "."); CNT.setdefault(u, np.zeros(len(fs), int))[gi] += 1; rows_by_u.setdefault(u, []).append(r)
        for u, rr in rows_by_u.items():
            KDR[u] = KDR.get(u, 0) + np.asarray(XA[rr].sum(0)).ravel(); KDD[u] = KDD.get(u, 0) + tcall[rr].sum()
        X_ = XA[ntc]; tc = tcall[ntc].astype(np.float32)
        C_ = (sp.diags(1e4 / tc) @ X_).tocsr(); NTCX.append(C_); NTCR.append(X_.tocsr()); NTCD.append(tc.astype(np.float64)); NN.append(C_.shape[0]); DET += np.asarray((C_ > 0).sum(0)).ravel()
        print(os.path.basename(f), C_.shape[0], flush=True); del t, o, XA
    det = DET / sum(NN); cg = np.flatnonzero((det >= .01) & (sym != ".")); assert (sym[cg].astype(str) == FU["genes"].astype(str)).all()
    NTCX = [m[:, cg].tocsr() for m in NTCX]; NTCR = [m[:, cg].tocsr() for m in NTCR]; SUM = [np.asarray(m.sum(0)).ravel() for m in NTCX]; SUMR = [np.asarray(m.sum(0)).ravel() for m in NTCR]; SUMD = [d.sum() for d in NTCD]
    keys = {}
    for g in sorted({k[0] for k in CNT}):
        ks = sorted(k for k in CNT if k[0] == g)
        for c, k in enumerate(ks): keys[f"{g}|construct{c + 1}" if g in dual else f"{g}|all"] = k
    assert all(int(CNT[keys[u]].sum()) == int(n) for u, n in zip(units, FU["cells"])), "cell counts differ from m50"
    NU, NGc = len(units), len(cg); KDP = np.zeros((NU, NGc)); REFP = np.zeros((NU, NGc))
    for k, u in enumerate(units):
        ng = CNT[keys[u]]; n = ng.sum(); KDP[k] = KDR[keys[u]][cg] / KDD[keys[u]] * 1e4
        REFP[k] = sum(ng[gi] * SUMR[gi] / SUMD[gi] * 1e4 for gi in np.flatnonzero(ng)) / n
    DK = np.zeros((ND, NU, NGc), np.float32); DR = np.zeros_like(DK); PK = np.zeros_like(DK); PR = np.zeros_like(DK); rng = np.random.default_rng(20261209)
    for r in range(ND):
        for k, u in enumerate(units):
            ng = CNT[keys[u]]; n = ng.sum(); dsum = np.zeros(NGc); rmean = np.zeros(NGc); prk = np.zeros(NGc); pdk = 0.; prr = np.zeros(NGc)
            for gi in np.flatnonzero(ng):
                m = min(int(ng[gi]), NN[gi] - 1); idx = rng.choice(NN[gi], size=m, replace=False)
                ds = np.asarray(NTCX[gi][idx].sum(0)).ravel(); dsum += ds * (ng[gi] / m); rmean += ng[gi] * (SUM[gi] - ds) / (NN[gi] - m)
                rs = np.asarray(NTCR[gi][idx].sum(0)).ravel(); dd = NTCD[gi][idx].sum(); prk += rs * (ng[gi] / m); pdk += dd * (ng[gi] / m); prr += ng[gi] * (SUMR[gi] - rs) / (SUMD[gi] - dd) * 1e4
            DK[r, k] = dsum / n; DR[r, k] = rmean / n; PK[r, k] = prk / pdk * 1e4; PR[r, k] = prr / n
        print("draw", r, flush=True)
    np.savez_compressed(f"{O}/large_effects_stream.npz", units=units, kdp=KDP.astype(np.float32), refp=REFP.astype(np.float32), dk=DK, dr=DR, pk=PK, pr=PR); sys.exit(0)
# ---------------- finish
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
S_ = np.load(f"{O}/large_effects_stream.npz", allow_pickle=True); assert (S_["units"].astype(str) == units).all()
TU = [AL.get(u.split("|")[0], u.split("|")[0]) for u in units]; NTCm = FU["ntc_cp10k"]; KDm = FU["kd_cp10k"]
def per_tf(kd, ref, eps, floor=None, both0_drop=False):
    D_ = {}
    for k, t in enumerate(TU):
        a = np.full(NGn, np.nan); kk, rr = kd[k][ci], ref[k][ci]; v = np.log2((kk + eps) / (rr + eps)) if eps > 0 else np.where((kk > 0) & (rr > 0), np.log2(np.maximum(kk, 1e-30) / np.maximum(rr, 1e-30)), np.nan)
        if both0_drop: v = np.where((kk == 0) & (rr == 0), np.nan, v)
        a[mc] = v; D_.setdefault(t, []).append(a)
    M = np.vstack([np.nanmean(np.vstack(D_[t]), 0) if len(D_[t]) > 1 else D_[t][0] for t in TFS]); M[~OK] = np.nan; return M
NCt = {}
for k, t in enumerate(TU): b = np.full(NGn, np.nan); b[mc] = NTCm[k][ci]; NCt.setdefault(t, []).append(b)
CTRL = np.vstack([np.mean(NCt[t], 0) for t in TFS])
DEFS = {"(a) mean CP10k, pseudocount 0.1": dict(src="mean", eps=0.1), "(b) mean CP10k, pseudocount 0.01": dict(src="mean", eps=0.01),
        "(c) mean CP10k, no pseudocount, control CP10k >= 0.1": dict(src="mean", eps=0, floor=0.1), "(c) mean CP10k, no pseudocount, control CP10k >= 0.5": dict(src="mean", eps=0, floor=0.5),
        "(d) pseudo-bulk summed counts": dict(src="pool", eps=1e-3, drop=True)}
def build(dname, real=True, r=None):
    d = DEFS[dname]
    if d["src"] == "mean": kd, ref = (KDm, NTCm) if real else (S_["dk"][r], S_["dr"][r])
    else: kd, ref = (S_["kdp"], S_["refp"]) if real else (S_["pk"][r], S_["pr"][r])
    M = per_tf(kd, ref, d["eps"], both0_drop=d.get("drop", False))
    if "floor" in d: M[~(CTRL >= d["floor"])] = np.nan
    return M
MR = {k: build(k) for k in DEFS}; MN = {k: [build(k, False, r) for r in range(ND)] for k in DEFS}
assert np.allclose(np.nan_to_num(MR["(a) mean CP10k, pseudocount 0.1"])[OK], LFC[OK], atol=1e-5)
CUTS2 = [(2.0, "up >= 2x", lambda M: M >= 1), (2.0, "down <= 0.5x", lambda M: M <= -1), (1.5, "up >= 1.5x", lambda M: M >= np.log2(1.5)), (1.5, "down <= 1/1.5x", lambda M: M <= -np.log2(1.5))]
rows = []
for dn in DEFS:
    for c, lab, f in CUTS2:
        T = OK & np.nan_to_num(f(np.nan_to_num(MR[dn], nan=0.0)), nan=False) & np.isfinite(MR[dn]); n_ = T.sum(1)
        ch = [OK & f(np.nan_to_num(m, nan=0.0)) & np.isfinite(m) for m in MN[dn]]
        rows.append({"definition": dn, "call": lab, "testable pairs": int((OK & np.isfinite(MR[dn])).sum()), "pairs": int(T.sum()), "per TF median": float(np.median(n_)), "per TF max": int(n_.max()), "TFs with >= 10": int((n_ >= 10).sum()),
                     "chance pairs (mean of 10 draws)": float(np.mean([t.sum() for t in ch])), "chance range": f"{min(t.sum() for t in ch)}-{max(t.sum() for t in ch)}", "real / chance": T.sum() / max(np.mean([t.sum() for t in ch]), 1e-9), "Stage 1 linked among them": int((T & CUR).sum())})
LE = pd.DataFrame(rows)
dec = np.full(OK.shape, -1)
for i in range(NT): ok = np.flatnonzero(OK[i]); dec[i, ok] = pd.qcut(pd.Series(CTRL[i, ok]).rank(method="first"), 10, labels=False).values
rows = []
for dn in ("(a) mean CP10k, pseudocount 0.1", "(d) pseudo-bulk summed counts"):
    for d in range(10):
        m = OK & (dec == d)
        for c, lab, f in CUTS2[:2]:
            T = m & f(np.nan_to_num(MR[dn], nan=0.0)) & np.isfinite(MR[dn]); ch = np.mean([(m & f(np.nan_to_num(x, nan=0.0)) & np.isfinite(x)).sum() for x in MN[dn]])
            rows.append({"definition": dn, "control-expression decile": d + 1, "median control CP10k": float(np.median(CTRL[m])), "call": lab, "pairs": int(T.sum()), "chance (mean of 10)": ch})
LD = pd.DataFrame(rows)
# on-target
g_all = pd.Series(np.arange(len(FU["genes"])), index=FU["genes"].astype(str)); g_all = g_all[~g_all.index.duplicated(keep="last")]
OWN = {"HP1": "CBX3", "ZUFSP": "ZUP1"}; ot = []
for t in TFS:
    gname = OWN.get(t, t)
    if gname not in g_all.index: ot.append({"TF": t, "own gene": gname, "note": "own gene not in the expression matrix"}); continue
    gx = g_all[gname]; ks = [k for k, x in enumerate(TU) if x == t]
    ctl = np.mean([NTCm[k][gx] for k in ks]); kdm = np.mean([KDm[k][gx] for k in ks]); kdp = np.mean([S_["kdp"][k][gx] for k in ks]); rfp = np.mean([S_["refp"][k][gx] for k in ks])
    ot.append({"TF": t, "own gene": gname, "control CP10k": ctl, "knockdown CP10k (top-25 % cells)": kdm, "fold change (a) top-25 %": 2 ** np.mean([np.log2((KDm[k][gx] + .1) / (NTCm[k][gx] + .1)) for k in ks]),
               "fold change (d) pseudo-bulk top-25 %": (kdp / rfp) if rfp > 0 else np.nan})
OT = pd.DataFrame(ot); fa = OT["fold change (a) top-25 %"].dropna(); fd = OT["fold change (d) pseudo-bulk top-25 %"].dropna()
OTS = pd.DataFrame([{"definition": n, "TFs": len(v), "median": v.median(), "min": v.min(), "max": v.max(), "TFs below 0.5x": int((v < .5).sum()), "TFs below 0.25x": int((v < .25).sum())} for n, v in (("(a)", fa), ("(d)", fd))])
# top 30
Ma = MR["(a) mean CP10k, pseudocount 0.1"]; Md = MR["(d) pseudo-bulk summed counts"]; ex = OK & (CTRL >= 0.5) & np.isfinite(Ma); ii, jj = np.nonzero(ex); o = np.argsort(-np.abs(Ma[ii, jj]))[:30]
T30 = pd.DataFrame([{"TF": TFS[i], "gene": UG[j], "fold change (a)": 2 ** Ma[i, j], "fold change (d)": 2 ** Md[i, j], "z": Z[i, j], "control CP10k": CTRL[i, j], "Stage 1 link": bool(CUR[i, j])} for i, j in zip(ii[o], jj[o])])
n2 = (OK & np.isfinite(Ma) & (np.abs(Ma) >= 1)).sum(1); n2e = (ex & (np.abs(Ma) >= 1)).sum(1)
TT = pd.DataFrame({"TF": TFS, ">= 2x or <= 0.5x (a), all genes": n2, "same, control CP10k >= 0.5": n2e}).sort_values(">= 2x or <= 0.5x (a), all genes", ascending=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 300)
for nm, df in (("Large_effects", LE), ("by decile", LD), ("on-target summary", OTS), ("on-target", OT.sort_values("fold change (a) top-25 %")), ("top 30", T30), ("TFs with most", TT.head(12))): print("=====", nm); print(df.round(4).to_string(index=False), flush=True)
# figure
UPC, DNC, GRY, INK = "#C8553D", "#3B6FB6", "#9A9A9A", "#1A1A1A"
vr = Ma[ex]; vn = np.concatenate([m[OK & (CTRL >= 0.5) & np.isfinite(m)] for m in MN["(a) mean CP10k, pseudocount 0.1"]]); own = np.log2(fa.values)
bins = np.arange(-4.5, 2.51, 0.05)
for mode in ("slide", "paper"):
    rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "axes.linewidth": 0.9})
    f = plt.figure(figsize=(12.0, 6.4) if sl else (4.6, 3.0)); gs = f.add_gridspec(2, 1, height_ratios=[6, 1], hspace=0.08, left=0.09, right=0.98, top=0.95, bottom=0.13)
    a = f.add_subplot(gs[0]); h1, _ = np.histogram(vr, bins); h2, _ = np.histogram(vn, bins); h2 = h2 / ND; cx = (bins[:-1] + bins[1:]) / 2
    a.step(cx, np.where(h1 > 0, h1, np.nan), where="mid", color=INK, lw=1.4 if sl else 0.7, label=f"knockdown ({ex.sum():,} pairs)"); a.step(cx, np.where(h2 > 0, h2, np.nan), where="mid", color=GRY, lw=1.4 if sl else 0.7, label="control cells (mean of 10 draws)")
    a.set_yscale("log")
    for v, c in ((-1, DNC), (1, UPC)): a.axvline(v, color=c, ls="--", lw=1.0 if sl else 0.5)
    n_dn = int((vr <= -1).sum()); n_up = int((vr >= 1).sum()); a.text(-1.05, a.get_ylim()[1] * 0.5, f"≤ 0.5x: {n_dn:,}", ha="right", va="top", color=DNC); a.text(1.05, a.get_ylim()[1] * 0.5, f"≥ 2x: {n_up:,}", ha="left", va="top", color=UPC)
    a.set_ylabel("TF × gene pairs"); a.legend(frameon=False, loc="upper left"); a.set_xlim(bins[0], bins[-1]); plt.setp(a.get_xticklabels(), visible=False)
    b = f.add_subplot(gs[1], sharex=a); b.vlines(own, 0, 1, color=INK, lw=1.0 if sl else 0.5); b.set_yticks([]); b.set_ylabel("own\ngene", rotation=0, ha="right", va="center")
    for v, c in ((-1, DNC), (1, UPC)): b.axvline(v, color=c, ls="--", lw=1.0 if sl else 0.5)
    b.spines["left"].set_visible(False); b.set_xlabel("log2 fold change, knockdown / control (genes with control CP10k ≥ 0.5)")
    xt = [-4, -3, -2, -1, 0, 1, 2]; b.set_xticks(xt); b.set_xticklabels([f"{v}\n({2 ** v:g}x)" for v in xt])
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/fc_large_effects_expressed_genes_{mode}.{e}", dpi=200 if sl else 600)
    plt.close(f)
W = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None); W["Large_effects"] = LE; W["Large_effects_by_decile"] = LD; W["Large_effects_on_target"] = pd.concat([OTS, OT], ignore_index=True); W["Large_effects_top30"] = pd.concat([T30, TT], ignore_index=True)
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in W.items(): v.to_excel(w, sheet_name=k[:31], index=False)
print("done", flush=True)
