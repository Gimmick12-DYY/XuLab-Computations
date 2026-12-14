# m77 amendment 1 (SPEC.md): readouts 1-7 of the panel gain. Report only.
import sys, os, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
from m77_stats import *
from multiprocessing import Pool
RUNGS = ["S1", "C1", "C2", "S2", "S2A", "S3"]; RL = [0.5, 1, 2, 5, 10, 20, 30, 50, 70, 90]; AZ = np.abs(Z); POS = OK & (AZ >= 2); assert POS.sum() == 63954; NG = OK.shape[1]
DEV = SET == "development"; SETS = {"dev": np.flatnonzero(DEV), "test": np.flatnonzero(~DEV)}; NL = LINK.sum(1); BROAD = ["RBBP4", "XPA", "RBBP7", "NFYA", "E2F3", "ZNF507", "DDIT3", "SOX4", "NME2", "ZNF703"]; grp = np.where(np.isin(TFS, BROAD), "broad", np.where(NL == 0, "no linked genes", "other")); print(pd.Series(grp).value_counts().to_dict())
ta, ga = np.nonzero(OK); td, gd = np.nonzero(POS)
def load(tag):
    d = np.load(f"{O}/fit/{tag}.npz", allow_pickle=True); t, g = (td, gd) if tag.endswith("_dir") else (ta, ga); assert (d["ti"] == t).all() and (d["gj"] == g).all(); S = np.full(OK.shape, np.nan); S[t, g] = d["pred"]; return S
def groups_(s, y, w=None):
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o].astype(float); w = np.ones(len(s)) if w is None else w[o]; e = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]; return np.r_[0, np.cumsum(w)[e]], np.r_[0, np.cumsum(w * y)[e]]
def ap(K, H): return 100 * np.sum(np.diff(H) * H[1:] / np.maximum(K[1:], 1e-12)) / H[-1]
def at_k(K, H, k): j = np.clip(np.searchsorted(K, k, side="left"), 1, len(K) - 1); return H[j - 1] + (H[j] - H[j - 1]) * (k - K[j - 1]) / (K[j] - K[j - 1])
def at_r(K, H, r): h = r / 100 * H[-1]; j = np.clip(np.searchsorted(H, h, side="left"), 1, len(H) - 1); return 100 * h / (K[j - 1] + (K[j] - K[j - 1]) * (h - H[j - 1]) / max(H[j] - H[j - 1], 1e-12))
def per_tf_cut(S, I):
    ks = np.arange(1, NG + 1); H = np.zeros(len(ks)); K = np.zeros(len(ks))
    for i in I: g = OK[i]; a, b = groups_(S[i, g], POS[i, g]); kk = np.minimum(ks, g.sum()); H += at_k(a, b, kk); K += kk
    return np.r_[0, K], np.r_[0, H]
SC = {r: load(f"{r}_z2") for r in RUNGS}; RG = {r: load(f"{r}_reg") for r in RUNGS}; SP_ = {r: load(f"{r}_spec") for r in RUNGS}; DI = {r: load(f"{r}_dir") for r in RUNGS}
T1, T1s, CUR, T2, T7 = [], [], {}, [], []
for sn, I in SETS.items():
    M = OK[I]; n1 = int(LINK[I].sum()); h1 = int((LINK & POS)[I].sum()); tot = int(POS[I].sum()); base = 100 * tot / M.sum(); T1s.append(dict(set=sn, score="Stage 1 list", AP=np.nan, precision_at_stage1_size=100 * h1 / n1, recall_at_stage1_size=100 * h1 / tot, base_rate=base, pairs=n1))
    for r in RUNGS:
        for cut in ("pooled", "per TF"):
            K, H = groups_(SC[r][I][M], POS[I][M]) if cut == "pooled" else per_tf_cut(SC[r], I); hk = at_k(K, H, n1); T1s.append(dict(set=sn, score=f"{r} {cut}", AP=ap(K, H), precision_at_stage1_size=100 * hk / n1, recall_at_stage1_size=100 * hk / tot, base_rate=base, pairs=n1)); T1.append(dict(set=sn, rung=r, cut=cut, **{f"R{x}": at_r(K, H, x) for x in RL})); CUR[f"{sn}|{r}|{cut}"] = np.array([at_r(K, H, x) for x in np.linspace(.2, 100, 500)])
    for fr in (10, 25):
        for r in RUNGS + ["all linked"]:
            h = n = 0
            for i in I:
                g = np.flatnonzero(LINK[i])
                if not len(g): continue
                k = len(g) if r == "all linked" else int(np.ceil(fr / 100 * len(g))); a, b = groups_(SC[r][i, g], POS[i, g]) if r != "all linked" else (np.array([0, k]), np.array([0, POS[i, g].sum()])); h += at_k(a, b, k); n += k
            T2.append(dict(set=sn, top_percent=fr if r != "all linked" else 100, rung=r, genes_kept=n, precision=100 * h / n, recall=100 * h / tot))
    for r in RUNGS:
        m = POS[I]; s, u = DI[r][I][m], (Z[I][m] > 0); rk = rankdata(s); n1_, n0 = u.sum(), (~u).sum(); T7.append(dict(set=sn, rung=r, responders=len(u), up_share=100 * u.mean(), called_right=100 * np.mean((s >= .5) == u), AUROC=(rk[u].sum() - n1_ * (n1_ + 1) / 2) / (n1_ * n0)))
T2 = pd.DataFrame(T2).drop_duplicates(["set", "top_percent", "rung"]); T1, T1s, T7 = map(pd.DataFrame, (T1, T1s, T7))
def zr(x): x = rankdata(x); return (x - x.mean()) / x.std()
def wc(a, b, w): w = w / w.sum(); ma, mb = (w * a).sum(), (w * b).sum(); return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())
def one(i):
    g = OK[i]; n = g.sum(); rng = np.random.default_rng(20261214 + i); y = POS[i, g]; d = dict(TF=TFS[i], set="dev" if DEV[i] else "test", group=grp[i], linked_genes=int(NL[i]), responders=int(y.sum()), base_rate=100 * y.mean())
    for r in RUNGS: d[f"AP_{r}"] = ap(*groups_(SC[r][i, g], y)); d[f"rho_{r}"] = spear(RG[r][i, g], Z[i, g])
    a, b, c = zr(RG["S1"][i, g]), zr(RG["S2"][i, g]), zr(Z[i, g]); A, B = [], []
    for _ in range(1000): w = rng.multinomial(n, np.full(n, 1 / n)).astype(float); A.append(ap(*groups_(SC["S2"][i, g], y, w)) - ap(*groups_(SC["S1"][i, g], y, w))); B.append(wc(b, c, w) - wc(a, c, w))
    for nm, v, e in (("AP", A, d["AP_S2"] - d["AP_S1"]), ("rho", B, d["rho_S2"] - d["rho_S1"])): d[f"gain_{nm}"] = e; d[f"gain_{nm}_lo"], d[f"gain_{nm}_hi"] = np.percentile(v, [2.5, 97.5])
    return d
with Pool(int(os.environ.get("SLURM_CPUS_PER_TASK", 4))) as p: T3 = pd.DataFrame(p.map(one, range(NT), chunksize=2))
PAIRS = [("S2", "S1"), ("C1", "S1"), ("C2", "S1"), ("S3", "S1"), ("S2A", "S1"), ("S2", "C1"), ("S2A", "C1"), ("S2", "C2"), ("S3", "S2")]; GT = []
for sn in ("dev", "test"):
    for gn in ("all", "broad", "no linked genes", "other"):
        q = T3[(T3.set == sn) & ((T3.group == gn) if gn != "all" else True)]
        if not len(q): continue
        for a, b in PAIRS:
            for m in ("AP", "rho"): d = (q[f"{m}_{a}"] - q[f"{m}_{b}"]).values; bs = d[np.random.default_rng(20261214).integers(0, len(d), (10000, len(d)))].mean(1); GT.append(dict(set=sn, group=gn, TFs=len(d), measure=m, comparison=f"{a} - {b}", mean_a=q[f"{m}_{a}"].mean(), mean_b=q[f"{m}_{b}"].mean(), gain=d.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), TFs_gain=int((d > 0).sum())))
GT = pd.DataFrame(GT); CNT = T3.assign(ap_up=T3.gain_AP_lo > 0, ap_dn=T3.gain_AP_hi < 0, rho_up=T3.gain_rho_lo > 0, rho_dn=T3.gain_rho_hi < 0).groupby(["set", "group"])[["ap_up", "ap_dn", "rho_up", "rho_dn"]].sum().join(T3.groupby(["set", "group"]).size().rename("TFs")).reset_index()
T4 = []
def curve(k, d, S):
    for sn, I in SETS.items(): M = OK[I]; K, H = groups_(S[I][M], POS[I][M]); T4.append(dict(k=k, draw=d, set=sn, AP_pooled=ap(K, H), AP_mean_per_TF=np.mean([ap(*groups_(S[i, OK[i]], POS[i, OK[i]])) for i in I]), precision_at_recall10=at_r(K, H, 10)))
curve(0, 0, SC["S1"]); curve(79, 0, SC["S2"])
for k in (1, 3, 10, 30):
    for d in range(10): curve(k, d, load(f"K{k}d{d}_z2"))
T4 = pd.DataFrame(T4); C4 = T4.groupby(["set", "k"])[["AP_pooled", "AP_mean_per_TF", "precision_at_recall10"]].agg(["mean", "min", "max"]).reset_index(); C4.columns = [" ".join(c).strip() for c in C4.columns]
T5 = []
for lab in ("z2", "reg"):
    d = np.load(f"{O}/fit/S2_{lab}.npz", allow_pickle=True); im = d["imp"].mean(0); im = 100 * im / im.sum(); nm = d["names"].astype(str); s = pd.Series({n: v for n, v in zip(nm, im)}); kind = lambda n: n.split(":")[1] if ":" in n else ("others, summary" if n.startswith("others") else "own binding (S1)"); q = s.groupby(kind).sum().sort_values(ascending=False); T5.append(pd.DataFrame({"label": lab, "source": q.index, "share_of_gain_%": q.values}))
T5 = pd.concat(T5); T5["has_knockdown"] = T5.source.isin(TFS)
ST, PT, MX = [], [], {}; ALLR = list(range(NT)); G = {"all": set(ALLR), "dev": set(SETS["dev"]), "test": set(SETS["test"]), "A1 top 5": set(np.load(f"{O}/partA.npz", allow_pickle=True)["setA"])}
for r in ("S1", "C1", "S2", "S3"): MX[r] = mat(RG[r], Z, ALLR, False); a, b = stats(MX[r], ALLR, f"{r} regression vs signed z", G); ST += a; PT.append(b)
Ss, _ = specific(np.nan_to_num(F["Z"]).astype(float)); Ss = np.nan_to_num(Ss)
for r in ("S1", "S2", "S3"): m = mat(SP_[r], Ss, ALLR, False); MX[f"{r}_specific"] = m; a, b = stats(m, ALLR, f"{r} TF-specific response (secondary)", G); ST += a; PT.append(b)
ST, PT = pd.DataFrame(ST), pd.concat(PT); np.savez_compressed(f"{O}/panel_eval.npz", grid=np.linspace(.2, 100, 500), **{f"pr|{k}": v for k, v in CUR.items()}, **{f"M_{k}": v for k, v in MX.items()}, tfs=TFS)
A_ = [pd.read_csv(f"{O}/{f}.tsv", sep="\t") for f in ("partA_stats", "partA_per_tf", "partA_chip_sources")]
DESC = [("S1", "this TF's own binding"), ("C1", "S1 + gene-level HEK293T ATAC and ChromHMM"), ("C2", "S1 + pooled panel totals, no TF identity"), ("S2", "S1 + binding of the 79 panel TFs"), ("S2A", "S2 + gene-level ATAC and ChromHMM"), ("S3", "S2 + candidate partners and coordinated-binding links")]
with pd.ExcelWriter(f"{O}/panel_gain.xlsx") as w:
    for n, d in (("rungs", pd.DataFrame(DESC, columns=["rung", "inputs"])), ("1_PR_summary", T1s), ("1_precision_at_recall", T1), ("2_top_linked", T2), ("3_per_TF_gain", T3), ("3_mean_gain", GT), ("3_TF_counts", CNT), ("4_gain_curve", C4), ("4_gain_curve_draws", T4), ("5_importance", T5), ("6_matrix_stats", ST), ("6_matrix_per_TF", PT), ("7_direction", T7), ("A_stats", A_[0]), ("A_per_TF", A_[1]), ("A_bulk_ChIP_files", A_[2])): d.to_excel(w, sheet_name=n, index=False)
    for r, m in MX.items(): pd.DataFrame(m, TFS, TFS).rename_axis("predicted (row) x knockdown (column)").to_excel(w, sheet_name=f"matrix_{r}")
    pd.DataFrame(np.load(f"{O}/partA.npz", allow_pickle=True)["M_actual_vs_actual"], TFS, TFS).rename_axis("half 1 (row) x half 2 (column)").to_excel(w, sheet_name="matrix_actual_vs_actual")
for r in ("S1", "S2"): pd.DataFrame(np.rint(MX[r] * 1000).astype(int), TFS, TFS).rename_axis("TF").to_csv(f"{O}/matrix_{r}_x1000.tsv", sep="\t")
pd.set_option("display.width", 330); pd.set_option("display.max_rows", 900); pd.set_option("display.max_columns", 60)
for n, d in (("1 summary", T1s), ("1 precision at recall", T1), ("2", T2), ("3 mean gain", GT), ("3 counts", CNT), ("3 per TF", T3), ("4", C4), ("5", T5.groupby("label").head(19)), ("6", ST), ("7", T7)): print("\n##", n); print(d.round(4).to_string(index=False))
print("done")
