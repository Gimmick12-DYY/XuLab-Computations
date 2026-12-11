# m64 Amendment 3 (SPEC.md): all-pairs precision-recall curves on the 20 test TFs, one per model. Report only; no refit beyond task 16.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = "/work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml"; O = f"{B}/out"; PL = f"{B}/plots"
F = np.load(f"{O}/features.npz", allow_pickle=True); OK = F["OK"]; Zf = np.nan_to_num(F["Z"]); LINK = (F["FA"][:, :, 0] > 0) & OK
POS = OK & (np.abs(Zf) >= 2); assert int(POS.sum()) == 63954
TST = F["tf_set"].astype(str) == "heldout"; assert TST.sum() == 20; NT, NG = OK.shape
TOT = int(POS[TST].sum()); NP = int(OK[TST].sum()); BASE = 100 * TOT / NP
S1N = int(LINK[TST].sum()); S1H = int((LINK & POS)[TST].sum()); S1 = (100 * S1H / TOT, 100 * S1H / S1N)
print(f"test pairs {NP:,} targets {TOT:,} base rate {BASE:.3f} %; Stage 1 {S1N:,} links, {S1H:,} in both, recall {S1[0]:.2f} % precision {S1[1]:.2f} %", flush=True)
MOD = [("ABC", "ABC features only", "#D98C1F"), ("ABC+R", "ABC + RNA-seq", "#3B6FB6"), ("ABC+R+X", "ABC + RNA-seq + other external", "#B83A2E"), ("R+X", "RNA-seq + other external (no ABC)", "#2C7A6B")]
def score(rung):
    d = np.load(f"{O}/pred_allpairs_{rung.replace('+', '_')}_lgb.npz"); S = np.full((NT, NG), np.nan); S[d["ti"], d["gj"]] = d["test"]
    assert np.isfinite(S[OK & TST[:, None]]).all(); return S
def groups(s, y):
    """tie groups in descending score: cumulative pairs and hits at each group end (with a leading 0)."""
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]; e = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    return np.r_[0, e + 1].astype(float), np.r_[0, np.cumsum(y)[e]].astype(float)
def at_k(K, H, k):
    """expected hits when keeping k pairs (linear within a tie group)."""
    j = np.clip(np.searchsorted(K, k, side="left"), 1, len(K) - 1); return H[j - 1] + (H[j] - H[j - 1]) * (k - K[j - 1]) / (K[j] - K[j - 1])
def at_recall(K, H, r):
    """pairs kept and precision when expected hits reach r % of targets (linear within the tie group)."""
    h = r / 100 * TOT; j = np.clip(np.searchsorted(H, h, side="left"), 1, len(H) - 1)
    k = K[j - 1] + (K[j] - K[j - 1]) * (h - H[j - 1]) / max(H[j] - H[j - 1], 1e-12); return k, 100 * h / k
RL = [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
ROWS, CA, CB, EXTRA = [], {}, {}, []
ti, gj = np.nonzero(OK & TST[:, None])
for rung, lab, _ in MOD:
    S = score(rung); s = S[ti, gj]; y = POS[ti, gj]
    K, H = groups(s, y); CA[lab] = (100 * H[1:] / TOT, 100 * H[1:] / K[1:])
    hk = at_k(K, H, S1N); EXTRA.append({"model": lab, "item": "curve A at Stage 1 list size", "pairs kept": S1N, "expected in both": hk, "recall %": 100 * hk / TOT, "precision %": 100 * hk / S1N, "tie groups": len(K) - 1, "largest tie group (pairs)": int(np.diff(K).max())})
    if rung == "ABC":
        lk = LINK[ti, gj]; us = np.unique(s[~lk]); nl = int(lk.sum()); hl = at_k(K, H, nl)
        EXTRA.append({"model": lab, "item": f"linked pairs used up (k = {nl:,} linked test pairs; unlinked pairs share {len(us)} score value(s); linked pairs scored above it: {int((s[lk] > us.max()).sum()):,})", "pairs kept": nl, "expected in both": hl, "recall %": 100 * hl / TOT, "precision %": 100 * hl / nl})
    # curve B: per-TF top k
    kmax = int(OK[TST].sum(1).max()); ks = np.arange(10, kmax + 1); hits = np.zeros(len(ks)); kept = np.zeros(len(ks))
    for i in np.flatnonzero(TST):
        g = np.flatnonzero(OK[i]); Ki, Hi = groups(S[i, g], POS[i, g]); kk = np.minimum(ks, len(g)); hits += at_k(Ki, Hi, kk); kept += kk
    CB[lab] = (100 * hits / TOT, 100 * hits / kept, ks, kept)
    for r in RL:
        k, p = at_recall(K, H, r); row = {"model": lab, "recall %": r, "A: pooled ranking, precision %": p, "A: pairs kept": k}
        rb, pb = CB[lab][0], CB[lab][1]; j = np.flatnonzero(rb >= r - 1e-9)
        if r < rb[0] - 1e-9 or not len(j): row.update({"B: per-TF top k, precision %": np.nan, "B: k genes per TF": np.nan, "B: pairs kept": np.nan, "B: note": f"k = 10 already gives recall {rb[0]:.2f} %" if r < rb[0] else "not reached"})
        else:
            j = j[0]
            if j > 0:  # linear between k steps
                f = (r - rb[j - 1]) / (rb[j] - rb[j - 1]); kp = kept[j - 1] + f * (kept[j] - kept[j - 1]); hh = r / 100 * TOT; row.update({"B: per-TF top k, precision %": 100 * hh / kp, "B: k genes per TF": ks[j - 1] + f, "B: pairs kept": kp, "B: note": ""})
            else: row.update({"B: per-TF top k, precision %": pb[0], "B: k genes per TF": 10, "B: pairs kept": kept[0], "B: note": f"k = 10 gives recall {rb[0]:.2f} %"})
        ROWS.append(row)
    print(lab, "done", flush=True)
R = pd.DataFrame(ROWS); E = pd.DataFrame(EXTRA)
REF = pd.DataFrame([{"item": "test TFs", "value": 20}, {"item": "test pairs (OK, own gene removed)", "value": NP}, {"item": "|z| >= 2 targets", "value": TOT}, {"item": "base rate %", "value": BASE},
                    {"item": "Stage 1 links", "value": S1N}, {"item": "Stage 1 in both", "value": S1H}, {"item": "Stage 1 precision %", "value": S1[1]}, {"item": "Stage 1 recall %", "value": S1[0]}])
NOTES = ["m64 Amendment 3. Each LightGBM model was trained on all TF x gene pairs of the 43 development TFs (secondary frame; non-links have link = no and ABC features 0), test predictions from models that saw neither the TF nor the chromosome. ABC, ABC + R + X and R + X: saved predictions, no refit. ABC + R: fitted for this amendment (m64_fit.py task 16, same frozen settings).",
         "Curve A: one ranking of all test pairs pooled over TFs. Curve B: each TF keeps its top k genes (k = 10 ... all), counts pooled. Ties: expected hits within a tie group. Recall = in both / all |z| >= 2 targets of the 20 test TFs; precision = in both / pairs kept.",
         "Curve B rows: values between integer k are linear interpolation between neighbouring k."]
os.makedirs(O, exist_ok=True)
with pd.ExcelWriter(f"{O}/all_pairs_pr_curve.xlsx") as w:
    R.to_excel(w, sheet_name="All_pairs_PR_curve", index=False); E.to_excel(w, sheet_name="points", index=False); REF.to_excel(w, sheet_name="reference", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
for mode in ("slide", "paper"):
    Pp = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12, "axes.linewidth": 0.9, "lines.linewidth": 2.0})
    else: plt.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "lines.linewidth": 0.9})
    fig, ax = plt.subplots(figsize=(7.5, 5.6) if sl else (3.5, 2.7)); fig.subplots_adjust(left=0.12, right=0.97, bottom=0.13, top=0.96)
    for rung, lab, c in MOD:
        r_, p_ = CA[lab]; ax.plot(np.r_[0, r_], np.r_[p_[0], p_], color=c, label=lab, drawstyle="default")
    ax.axhline(BASE, color="#9A9A9A", ls="--", lw=1.0 if sl else 0.5, zorder=0, label=f"base rate ({BASE:.1f} %)")
    ax.plot([S1[0]], [S1[1]], "D", color=Pp.neutral.ink, ms=9 if sl else 4, zorder=5, label="Stage 1 list")
    ax.set_xlim(0, 100); ax.set_ylim(0, min(100, 1.05 * max(np.nanmax(CA[l][1][np.r_[CA[l][0]] >= 0.5]) for _, l, _ in MOD)))
    ax.set_xlabel("Recall (% of |z| ≥ 2 targets)"); ax.set_ylabel("Precision (%)"); ax.legend(frameon=False, loc="upper right")
    os.makedirs(PL, exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/stage2_all_pairs_precision_recall_curve_{mode}.{ext}", dpi=300 if sl else 600)
    plt.close(fig)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 300)
print(REF.to_string(index=False)); print(E.round(3).to_string(index=False)); print(R.round(3).to_string(index=False)); print("done")
