# m67 Amendment 1: centred recount (A), source of the global shift (B), four versions at 1.25 / 1.3 / 1.4x with split-half reproducibility (C).
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
from scipy.stats import spearmanr
R = "/work/users/d/y/dyy12/XuLab/regulatome"; s = open(f"{R}/m57_stage1_q_cutoff/m57_report_q05.py").read(); exec(s[:s.index("RULES = {")])
assert int(CUR.sum()) == 183470
B = f"{R}/m67_fc_cutoff_distribution"; O = f"{B}/out"; PL = f"{B}/plots"
L = CUR & OK; NL = int(L.sum()); NT = len(TFS)
NZ = np.load(f"{O}/noise_draws.npz"); assert (NZ["tfs"].astype(str) == np.asarray(TFS)).all(); NOISE = NZ["noise_lfc"].astype(float); ND = NOISE.shape[0]
def centre(M):
    med = np.array([np.median(M[i, OK[i]]) for i in range(NT)]); C = M - med[:, None]; C[~OK] = 0; return C, med
LC, medR = centre(LFC); NCs = [centre(NOISE[r]) for r in range(ND)]; medN = np.array([m for _, m in NCs])
CUTS = [1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.5, 1.75, 2.0]
def cnt(M, c):
    return (OK & (M >= np.log2(c))).sum(1), (OK & (M <= -np.log2(c))).sum(1)
rows = []
for c in CUTS:
    ru, rd = cnt(LC, c); ch = [cnt(NCs[r][0], c) for r in range(ND)]
    cu = np.array([np.median(u) for u, _ in ch]); cd = np.array([np.median(d) for _, d in ch]); ce = np.array([np.median(u + d) for u, d in ch])
    rr, rdw = cnt(LFC, c)
    rows.append({"cutoff": f"{c}x", "centred real up": float(np.median(ru)), "centred chance up": float(np.median(cu)), "centred real down": float(np.median(rd)), "centred chance down": float(np.median(cd)),
                 "centred real either": float(np.median(ru + rd)), "centred chance either": float(np.median(ce)), "raw real up (reference)": float(np.median(rr)), "raw real down (reference)": float(np.median(rdw)),
                 "centred chance up, range over draws": f"{cu.min():g}-{cu.max():g}", "centred chance down, range over draws": f"{cd.min():g}-{cd.max():g}"})
TA = pd.DataFrame(rows)
MED = pd.DataFrame([{"set": "real knockdown", "per-TF median fold change: median": 2 ** np.median(medR), "min": 2 ** medR.min(), "max": 2 ** medR.max(), "25 %": 2 ** np.percentile(medR, 25), "75 %": 2 ** np.percentile(medR, 75)},
                    {"set": "chance draws (63 TFs x 10 draws)", "per-TF median fold change: median": 2 ** np.median(medN), "min": 2 ** medN.min(), "max": 2 ** medN.max(), "25 %": 2 ** np.percentile(medN, 25), "75 %": 2 ** np.percentile(medN, 75)}])
# B
U = pd.read_csv(f"{O}/shift_cell_stats_units.tsv", sep="\t"); U["TF"] = [AL.get(u.split("|")[0], u.split("|")[0]) for u in U.unit]
U["UMI ratio (mean)"] = U["knockdown mean UMI"] / U["control mean UMI (lane-matched)"]; U["UMI ratio (median)"] = U["knockdown median UMI"] / U["control median UMI (lane-matched)"]; U["genes ratio (median)"] = U["knockdown median genes"] / U["control median genes (lane-matched)"]
PB = U.groupby("TF")[["cells", "UMI ratio (mean)", "UMI ratio (median)", "genes ratio (median)"]].agg({"cells": "sum", "UMI ratio (mean)": "mean", "UMI ratio (median)": "mean", "genes ratio (median)": "mean"}).reindex(TFS)
assert PB.notna().all().all(), PB[PB.isna().any(axis=1)]
PB["per-TF median fold change"] = 2 ** medR; PB = PB.reset_index().rename(columns={"index": "TF"})
SB = []
for col in ("UMI ratio (mean)", "UMI ratio (median)", "genes ratio (median)"):
    rho, p = spearmanr(PB[col], medR); SB.append({"measure": col, "median over TFs": PB[col].median(), "min": PB[col].min(), "max": PB[col].max(), "Spearman with per-TF median log2FC": rho, "p": p})
rho, p = spearmanr(PB["cells"], medR); SB.append({"measure": "top-25% cells per TF", "median over TFs": PB["cells"].median(), "min": PB["cells"].min(), "max": PB["cells"].max(), "Spearman with per-TF median log2FC": rho, "p": p})
SB = pd.DataFrame(SB)
# C
H = np.load(f"{R}/m66_abc_diagnosis_fc50/out/halves.npz", allow_pickle=True); hu = H["units"].astype(str); hg = pd.Series(np.arange(len(H["genes"])), index=H["genes"].astype(str)); hg = hg[~hg.index.duplicated(keep="last")]; gx = hg.reindex(np.asarray(UG)).values; assert np.isfinite(gx).all(); gx = gx.astype(int)
grp = {}
for k, u in enumerate(hu): grp.setdefault(AL.get(u.split("|")[0], u.split("|")[0]), []).append(k)
NS = H["lfc_a"].shape[1]; HA, HB = [], []
for s_ in range(NS):
    a = np.vstack([H["lfc_a"][grp[t], s_][:, gx].mean(0) for t in TFS]); b = np.vstack([H["lfc_b"][grp[t], s_][:, gx].mean(0) for t in TFS]); a[~OK] = 0; b[~OK] = 0; HA.append(a); HB.append(b)
def call(M, c, mode):
    return OK & (M <= -np.log2(c)) if mode == "down" else OK & (np.abs(M) >= np.log2(c))
rows = []
for c in (1.25, 1.3, 1.4):
    for cen in (False, True):
        for mode in ("either", "down"):
            M = LC if cen else LFC; T = call(M, c, mode); n_ = T.sum(1); ib = int((L & T).sum())
            sh = []
            for s_ in range(NS):
                a, b = (centre(HA[s_])[0], centre(HB[s_])[0]) if cen else (HA[s_], HB[s_]); TA_, TB_ = call(a, c, mode), call(b, c, mode); sh.append(100 * (TA_ & TB_).sum() / max(TA_.sum(), 1))
            ch = [call(NCs[r][0] if cen else NOISE[r], c, mode).sum() for r in range(ND)]
            rows.append({"cutoff": f"{c}x", "version": f"{'centred' if cen else 'raw'} {mode}", "targets (total)": int(T.sum()), "chance total (mean of 10 draws)": float(np.mean(ch)), "per TF median": float(np.median(n_)), "TFs >= 50": int((n_ >= 50).sum()),
                         "split-half reproducibility %, mean of 10": float(np.mean(sh)), "split-half min-max": f"{min(sh):.2f}-{max(sh):.2f}", "in both (Stage 1)": ib, "precision %": 100 * ib / NL, "recall %": 100 * ib / max(T.sum(), 1), "share of all pairs that are targets %": 100 * T.sum() / OK.sum()})
TC = pd.DataFrame(rows)
pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
print(TA.to_string(index=False)); print(MED.round(4).to_string(index=False)); print(SB.round(4).to_string(index=False)); print(PB.round(4).to_string(index=False)); print(TC.round(3).to_string(index=False), flush=True)
S = pd.read_excel(f"{O}/fc_cutoff_distribution.xlsx", sheet_name=None)
S["A_centred_counts"] = TA; S["A_per_TF_median_fold"] = MED; S["B_shift_source"] = SB; S["B_per_TF"] = PB; S["B_per_unit"] = U; S["C_versions"] = TC
with pd.ExcelWriter(f"{O}/fc_cutoff_distribution.xlsx") as w:
    for k, v in S.items(): v.to_excel(w, sheet_name=k, index=False)
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
m = TA[["centred real up", "centred real down"]].values; ch = TA[["centred chance up", "centred chance down"]].values
for mode in ("slide", "paper"):
    P = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 13, "axes.linewidth": 0.9})
    f, a = plt.subplots(figsize=(12.9, 5.9) if sl else (7.2, 2.6)); f.subplots_adjust(left=0.08, right=0.99, bottom=0.14 if sl else 0.18, top=0.93)
    x = np.arange(len(CUTS)); w = 0.2; fs = 12 if sl else 5; top = max(m.max(), ch.max())
    for v, col, off, nm in ((m[:, 0], "#C8553D", -1.5 * w, "up"), (ch[:, 0], "#BDBDBD", -0.5 * w, "control cells (chance)"), (m[:, 1], "#3B6FB6", 0.5 * w, "down"), (ch[:, 1], "#BDBDBD", 1.5 * w, None)):
        a.bar(x + off, v, width=w, color=col, label=nm)
        for xi, vi in zip(x + off, v): a.text(xi, vi + top * 0.012, f"{int(round(vi)):,}", ha="center", va="bottom", rotation=90, fontsize=fs, color=P.neutral.ink)
    a.set_xticks(x); a.set_xticklabels([f"{c:g}x" for c in CUTS]); a.set_xlim(-0.6, len(CUTS) - 0.4); a.set_ylim(0, top * 1.15)
    a.set_xlabel("fold-change cutoff after centring on each TF's median (up ≥ cutoff, down ≤ 1/cutoff)"); a.set_ylabel("median number of target genes per TF"); a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{int(v):,}")); a.legend(frameon=False)
    for e in ("png", "pdf", "svg"): f.savefig(f"{PL}/median_targets_per_TF_by_fc_cutoff_centred_with_noise_{mode}.{e}", dpi=300 if sl else 600)
    plt.close(f)
print("done", flush=True)
