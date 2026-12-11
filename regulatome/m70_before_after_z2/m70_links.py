# m70 Amendment 2 (SPEC.md): links per TF x target rule. Report only.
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

QK = os.environ.get("M70L_QUICK") == "1"; ND = 20 if QK else 200
if QK: O = f"{O}/quick"; PL = f"{PL}/quick"; os.makedirs(O, exist_ok=True); os.makedirs(PL, exist_ok=True)
AZ = np.abs(Zr); NP_ = int(OK.sum())
def topmask(A, n):
    M = np.zeros(A.shape, bool)
    for i in range(A.shape[0]):
        ok = np.flatnonzero(OK[i]); M[i, ok[np.argsort(-A[i, ok], kind="stable")[:n]]] = True
    return M
RULES = [(f"|z| >= {c:g}", (lambda c: lambda Zm: OK & (np.abs(Zm) >= c))(c)) for c in (2, 2.5, 3, 4, 5)] + [(f"top {n} per TF by |z|", (lambda n: lambda Zm: topmask(np.abs(Zm), n))(n)) for n in (100, 300)]
TR = {nm: f(Zr) for nm, f in RULES}; assert int(TR["|z| >= 2"].sum()) == 63954
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); assert list(F["tfs"].astype(str)) == TFS
TS_ = F["tf_set"].astype(str); DV = np.flatnonzero(TS_ == "development"); HO = np.flatnonzero(TS_ == "heldout"); assert len(DV) == 43 and len(HO) == 20
def s1(Lm, T, rows):
    O_ = OK[rows]; Lm = Lm[rows] & O_; T = T[rows] & O_; nl, nt, ib, npair = int(Lm.sum()), int(T.sum()), int((Lm & T).sum()), int(O_.sum())
    pr = 100 * ib / max(nl, 1); br = 100 * nt / npair
    return {"in both": ib, "precision %": pr, "recall %": 100 * ib / max(nt, 1), "base rate %": br, "share linked %": 100 * nl / npair, "precision / base rate": pr / br if br else np.nan}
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
def style(mode):
    rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.major.size": 4, "ytick.major.size": 4, "legend.fontsize": 12})
    else: plt.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.5})
    return sl
def toplinks(n):
    K = np.zeros_like(L)
    for i in range(NT):
        g = np.flatnonzero(L[i]); K[i, g[np.argsort(-S_cur[i, g], kind="stable")][:n]] = True
    return K
KS = [(f"top {n:,} links per TF", toplinks(n)) for n in (100, 300, 1000, 3000)] + [("all links", L.copy())]
ROWS = []
for kn, K in KS:
    # linked vs expression-matched random (unlinked = not in the TF's full Stage 1 list), pooled over TFs
    lin = {nm: [0.0, 0.0] for nm, _ in RULES}
    for i in np.flatnonzero(K.sum(1) > 0):
        rng = np.random.default_rng(20261211 + int(i)); ok = np.flatnonzero(OK[i]); lk = np.flatnonzero(K[i]); nl = np.setdiff1d(ok, np.flatnonzero(L[i]))
        dec = pd.qcut(pd.Series(NC[i, ok]).rank(method="first"), 10, labels=False).values; dg = np.full(NGn, -1); dg[ok] = dec
        if len(lk) > len(nl): lk = np.sort(rng.choice(lk, len(nl), replace=False))
        need = pd.Series(dg[lk]).value_counts().sort_index().to_dict(); pools = {d: nl[dg[nl] == d] for d in range(10)}
        G = [draw(rng, need, pools) for _ in range(ND)]
        for nm, _ in RULES:
            T = TR[nm][i]; lin[nm][0] += T[lk].sum(); lin[nm][1] += np.median([T[g].sum() for g in G])
    sw = b2(K, np.arange(NT), 200, 10000, 200)
    for nm, _ in RULES:
        T = TR[nm]; r = {"link set": kn, "rule": nm, "TFs with links": int((K.sum(1) > 0).sum()), "links": int(K.sum())}
        for lab, rows in (("all 63", np.arange(NT)), ("dev 43", DV), ("test 20", HO)):
            q = s1(K, T, rows); r.update({f"{lab}: precision %": q["precision %"], f"{lab}: base rate %": q["base rate %"], f"{lab}: precision / base rate": q["precision / base rate"], f"{lab}: TFs with links": int((K[rows].sum(1) > 0).sum())})
        obs = int((K & T).sum()); nu = sw[nm].values.astype(float)
        r.update({"linked / random (expression-matched, pooled)": lin[nm][0] / lin[nm][1] if lin[nm][1] else np.nan, "B2 swap ratio": obs / nu.mean() if nu.mean() else np.nan, "B2 p": (1 + (nu >= obs).sum()) / (1 + len(nu))})
        ROWS.append(r)
    print(kn, "done", flush=True)
RES = pd.DataFrame(ROWS)
NOTES = ["m70 Amendment 2. Link sets: top N Stage 1 links per TF by peak strength (S_cur, m69 topn rule) and all links. Rules as Amendment 1.", f"Linked vs random: {ND} expression-decile-matched draws per TF (random from genes not in the TF's full Stage 1 list); pooled = sum linked targets / sum of per-TF random medians.",
         "B2: curveball swaps within each link set (TF list sizes and gene link counts kept), 200 samples, burn 10,000, thin 200, seed 20261211; one-sided p.", "Precision / base rate per TF split (all 63, development 43, held-out 20 from m64)."]
if not QK:
    with pd.ExcelWriter(f"{O}/before_after_z2_counts.xlsx", mode="a", engine="openpyxl", if_sheet_exists="replace") as w: RES.to_excel(w, sheet_name="Links_per_TF", index=False)
with pd.ExcelWriter(f"{O}/links_per_tf_sweep.xlsx") as w: RES.to_excel(w, sheet_name="Links_per_TF", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
RN = [nm for nm, _ in RULES]; KN = [k for k, _ in KS]; XL = ["100", "300", "1,000", "3,000", "all"]; CM = plt.get_cmap("viridis")
for mode in ("slide", "paper"):
    sl = style(mode); fig, axs = plt.subplots(1, 3, figsize=(13.33, 5.6) if sl else (7.1, 2.6), gridspec_kw=dict(wspace=0.35)); fig.subplots_adjust(left=0.06, right=0.84, top=0.88, bottom=0.2 if sl else 0.22)
    for ax, col, yl in zip(axs, ("all 63: precision / base rate", "linked / random (expression-matched, pooled)", "B2 swap ratio"), ("Precision / base rate", "Linked / random genes", "Observed / swapped links")):
        for k, nm in enumerate(RN):
            v = [RES[(RES["link set"] == kn) & (RES.rule == nm)][col].iloc[0] for kn in KN]
            ax.plot(range(len(KN)), v, marker="o", color=CM(k / (len(RN) - 1)), lw=1.4 if sl else 0.7, ms=5 if sl else 2, label=nm)
        ax.axhline(1, color=INK, lw=0.8 if sl else 0.4, ls="--", zorder=0); ax.set_xticks(range(len(KN))); ax.set_xticklabels(XL); ax.set_xlabel("Links kept per TF (by peak strength)"); ax.set_ylabel(yl)
    axs[2].legend(title="Target rule", frameon=False, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=11 if sl else 5)
    fig.text(0.06, 0.02, "All 63 TFs. Dashed line: no better than chance. Precision / base rate: share of kept links that are targets over the share of all testable pairs that are targets.", fontsize=11 if sl else 5.5, color="#4D4D4D", va="bottom")
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/precision_by_links_per_TF_and_cutoff_{mode}.{ext}", dpi=200 if sl else 600)
    plt.close(fig)
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 40); print(RES.round(3).to_string(index=False)); print("done", flush=True)
