# m72 (SPEC.md): part C tables (dev first, then test) and figures for A, B, C. Report only.
import sys, os; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.stats import rankdata
def roc_auc_score(y, s):
    y = np.asarray(y); r = rankdata(s); n1 = y.sum(); n0 = len(y) - n1; return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m72_chromhmm_direction"; O = f"{B}/out"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True)
F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); OK = F["OK"]; Zf = np.nan_to_num(F["Z"]); AZ = np.abs(Zf); LINK = (F["FA"][:, :, 0] > 0) & OK; SET = F["tf_set"].astype(str); NT, NG = OK.shape; TFS = F["tfs"].astype(str)
RUNGS = ["ABC", "ABC+CHMM", "ABC+ATAC+CHMM", "ABC+ATAC+CHMM+K27"]; RL = {"ABC": "ABC only", "ABC+CHMM": "ABC + ChromHMM", "ABC+ATAC+CHMM": "ABC + ATAC + ChromHMM", "ABC+ATAC+CHMM+K27": "ABC + ATAC + ChromHMM + H3K27ac"}
SPL = {"dev 43 (cross-validated)": ("dev", SET == "development"), "test 20 (scored once)": ("test", SET == "heldout")}
def load(tag):
    d = np.load(f"{O}/pred_{tag}.npz"); out = {}
    for k in ("dev", "test"): S = np.full((NT, NG), np.nan); S[d["ti"], d["gj"]] = d[k]; out[k] = S
    return out
def groups(s, y):
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]; e = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]; return np.r_[0, e + 1].astype(float), np.r_[0, np.cumsum(y)[e]].astype(float)
def at_k(K, H, k): j = np.clip(np.searchsorted(K, k, side="left"), 1, len(K) - 1); return H[j - 1] + (H[j] - H[j - 1]) * (k - K[j - 1]) / (K[j] - K[j - 1])
def at_recall(K, H, r, tot): h = r / 100 * tot; j = np.clip(np.searchsorted(H, h, side="left"), 1, len(H) - 1); k = K[j - 1] + (K[j] - K[j - 1]) * (h - H[j - 1]) / max(H[j] - H[j - 1], 1e-12); return k, 100 * h / k
RLV = [0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, 95, 100]
RESP, CURV, PTS, DIR = [], [], [], []
for split_name, (key, sel) in SPL.items():
    for cz, cv in (("z2", 2), ("z3", 3)):
        T = OK & (AZ >= cv); tot = int(T[sel].sum()); n1 = int(LINK[sel].sum()); h1 = int((LINK & T)[sel].sum())
        RESP.append({"split": split_name, "label": f"|z| >= {cv}", "rung": "Stage 1 list (all links)", "keep": "100 %", "kept": n1, "in both": h1, "precision %": 100 * h1 / n1, "recall %": 100 * h1 / tot, "base rate % (all pairs)": 100 * tot / OK[sel].sum()})
        for rung in RUNGS:
            S = load(f"links_{cz}_{rung.replace('+', '_')}")[key]
            for fr in (0.75, 0.5, 0.25, 0.10):
                K = np.zeros((NT, NG), bool)
                for i in np.flatnonzero(sel):
                    g = np.flatnonzero(LINK[i])
                    if len(g): K[i, g[np.argsort(-S[i, g], kind="stable")][:int(np.ceil(fr * len(g)))]] = True
                kk, hh = int(K[sel].sum()), int((K & T)[sel].sum()); RESP.append({"split": split_name, "label": f"|z| >= {cv}", "rung": RL[rung], "keep": f"top {int(fr * 100)} % of each TF's links", "kept": kk, "in both": hh, "precision %": 100 * hh / kk, "recall %": 100 * hh / tot, "base rate % (all pairs)": 100 * tot / OK[sel].sum()})
            Sa = load(f"allpairs_{cz}_{rung.replace('+', '_')}")[key]; ti, gj = np.nonzero(OK & sel[:, None]); Kc, Hc = groups(Sa[ti, gj], T[ti, gj])
            hk = at_k(Kc, Hc, n1); PTS.append({"split": split_name, "label": f"|z| >= {cv}", "rung": RL[rung], "pairs kept (= Stage 1 list size)": n1, "expected in both": hk, "precision %": 100 * hk / n1, "recall %": 100 * hk / tot, "Stage 1 precision %": 100 * h1 / n1, "Stage 1 recall %": 100 * h1 / tot})
            for r in RLV: k, p = at_recall(Kc, Hc, r, tot); CURV.append({"split": split_name, "label": f"|z| >= {cv}", "rung": RL[rung], "recall %": r, "precision %": p, "pairs kept": k})
        # direction
        RS = LINK & T; ti, gj = np.nonzero(RS & sel[:, None]); y = (Zf[ti, gj] > 0).astype(int); n = len(y)
        tfmaj = sum(max((y[ti == i]).sum(), (ti == i).sum() - (y[ti == i]).sum()) for i in np.unique(ti))
        dv = np.nonzero(RS & (SET == "development")[:, None]); devmaj = int((Zf[dv] > 0).mean() >= 0.5); um = OK & ~LINK & T
        unl = np.array([int((Zf[i, um[i]] > 0).sum() >= (Zf[i, um[i]] < 0).sum()) for i in range(NT)])
        base = {"split": split_name, "label": f"|z| >= {cv}", "linked responders": n, "up": int(y.sum()), "down": int(n - y.sum())}
        DIR.append({**base, "model": "baseline: TF's own majority direction (uses that TF's labels)", "correct %": 100 * tfmaj / n, "AUROC": np.nan})
        DIR.append({**base, "model": f"baseline: dev-set majority ({'up' if devmaj else 'down'})", "correct %": 100 * (y == devmaj).mean(), "AUROC": np.nan})
        DIR.append({**base, "model": "baseline: TF's unlinked-responder majority", "correct %": 100 * (y == unl[ti]).mean(), "AUROC": np.nan})
        for rung in RUNGS:
            S = load(f"dir_{cz}_{rung.replace('+', '_')}")[key]; s = S[ti, gj]; DIR.append({**base, "model": RL[rung], "correct %": 100 * ((s >= 0.5).astype(int) == y).mean(), "AUROC": roc_auc_score(y, s) if 0 < y.sum() < n else np.nan})
RESP, CURV, PTS, DIR = map(pd.DataFrame, (RESP, CURV, PTS, DIR))
AB = pd.read_excel(f"{O}/m72_AB.xlsx", sheet_name=None)
NOTES = list(AB["notes"].note) + ["Part C: LightGBM with the m64 settings, TF x chromosome folds and seed; no RNA-seq, gene length, CpG or TSS-density feature; every feature comes from our linked peaks (0 for unlinked pairs). ChromHMM = strongest-peak class, peaks per class, ABC share per class, any R. ATAC = OmniATAC RPM of bound linked ABC elements and ATAC IDR peaks at linked summits. H3K27ac = RPM of bound linked ABC elements.",
         "Responder: keep top X % of each TF's links by score; recall over all |z| targets of the TF set. All-pairs curve: one pooled ranking of all OK pairs (tie groups expected), models trained on all pairs of dev TFs. Direction: models on linked responders, up = 1; correct = score >= 0.5. Dev numbers are cross-validated (5 TF x 5 chromosome folds); test models trained on all 43 dev TFs, fitted once with frozen settings."]
with pd.ExcelWriter(f"{O}/stage2_chromhmm_direction.xlsx") as w:
    for k in ("class_counts", "class_counts_peaks", "direction_pooled", "direction_per_TF", "direction_tests"): AB[k].to_excel(w, sheet_name=k, index=False)
    RESP.to_excel(w, sheet_name="rungs_responder", index=False); PTS.to_excel(w, sheet_name="rungs_allpairs_stage1_size", index=False); CURV.to_excel(w, sheet_name="rungs_allpairs_curve", index=False); DIR.to_excel(w, sheet_name="rungs_direction", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
# ---------------- figures
UP, DN, GR, INK = "#C8553D", "#3B6FB6", "#9A9A9A", "#1A1A1A"; CC = {"P": "#4D4D4D", "E": "#D98C1F", "R": "#6B4C9A", "O": "#CFCFCF"}
RC = {"ABC only": "#D98C1F", "ABC + ChromHMM": "#6B4C9A", "ABC + ATAC + ChromHMM": "#2C7A6B", "ABC + ATAC + ChromHMM + H3K27ac": "#B83A2E"}
def style(mode):
    rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 13, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12, "axes.linewidth": 0.9, "lines.linewidth": 1.8})
    else: plt.rcParams.update({"font.size": 6, "axes.labelsize": 6.5, "axes.titlesize": 6.5, "xtick.labelsize": 5.5, "ytick.labelsize": 6, "legend.fontsize": 5.5, "axes.linewidth": 0.5, "lines.linewidth": 0.8})
    return sl
def save(fig, name):
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/{name}.{ext}", dpi=300 if "slide" in name else 600)
    plt.close(fig)
A = AB["class_counts"]; A = A[A.TF != "TOTAL"].copy(); A = A[A.links > 0]; sh = A[[f"strongest {c}" for c in "PERO"]].div(A.links, axis=0); A = A.assign(**{f"s{c}": sh[f"strongest {c}"] for c in "PERO"}).sort_values("sR", ascending=False)
PO = AB["direction_pooled"]
for mode in ("slide", "paper"):
    sl = style(mode)
    # A: class of the strongest linked peak per TF
    fig, ax = plt.subplots(figsize=(13.33, 5.2) if sl else (7.1, 2.4)); fig.subplots_adjust(left=0.06, right=0.8, bottom=0.25, top=0.95); x = np.arange(len(A)); bot = np.zeros(len(A))
    for c, lab in zip("PERO", ("Promoter", "Enhancer", "Repressive", "Other")): ax.bar(x, 100 * A[f"s{c}"].values, bottom=bot, color=CC[c], width=0.85, label=lab); bot += 100 * A[f"s{c}"].values
    ax.set_xticks(x); ax.set_xticklabels(A.TF, rotation=90, fontsize=9 if sl else 4.5); ax.set_xlim(-0.6, len(A) - 0.4); ax.set_ylim(0, 100); ax.set_ylabel("Stage 1 links (%)"); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5), title="Strongest linked peak")
    save(fig, f"link_class_per_TF_{mode}")
    # B: pooled up share by class with references
    fig, axs = plt.subplots(1, 2, figsize=(13.33, 5.4) if sl else (7.1, 2.6), sharey=True); fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.9, wspace=0.08)
    for ax, cut in zip(axs, ("|z| >= 2", "|z| >= 3")):
        d = PO[(PO.cutoff == cut) & (PO["TF group"] == "all 63")].set_index("class").reindex(["P", "E", "R", "O", "any R", "no R"]); x = np.arange(len(d))
        ax.bar(x, d["linked up share %"], color=[CC.get(c, "#7A7A7A") for c in d.index], width=0.6, label="Linked genes")
        ax.errorbar(x - 0.42, d["ref2 up share % median"], yerr=[d["ref2 up share % median"] - d["ref2 2.5 %"], d["ref2 97.5 %"] - d["ref2 up share % median"]], fmt="o", color=GR, ms=5 if sl else 2, lw=1.2 if sl else 0.5, label="Random genes, expression-matched")
        ax.errorbar(x + 0.42, d["ref3 up share % median"], yerr=[(d["ref3 up share % median"] - d["ref3 2.5 %"]).fillna(0), (d["ref3 97.5 %"] - d["ref3 up share % median"]).fillna(0)], fmt="D", color=INK, ms=5 if sl else 2, lw=1.2 if sl else 0.5, label="Links swapped between TFs")
        ax.axhline(d["ref1 up share %"].iloc[0], color=GR, ls="--", lw=1 if sl else 0.5, label="Unlinked responders, same TFs")
        for xi, (u, dn) in enumerate(zip(d["linked up"], d["linked down"])): ax.text(xi, 1, f"{u:,}\n{dn:,}", ha="center", va="bottom", fontsize=9 if sl else 4, color="white" if xi < 3 else INK)
        ax.set_xticks(x); ax.set_xticklabels(["Promoter", "Enhancer", "Repressive", "Other", "Any R", "No R"]); ax.set_title(cut.replace(">=", "≥"), loc="left"); ax.set_ylim(0, 100)
    axs[0].set_ylabel("Responders going up (%)"); axs[1].legend(frameon=False, loc="upper right", fontsize=10 if sl else 4.5)
    save(fig, f"up_share_by_link_class_{mode}")
    # C: rungs
    fig, axs = plt.subplots(1, 3, figsize=(13.33, 5.0) if sl else (7.1, 2.5)); fig.subplots_adjust(left=0.06, right=0.98, bottom=0.34, top=0.9, wspace=0.35)
    for ax, sp in zip(axs[:2], SPL):
        d = RESP[(RESP.split == sp) & (RESP.label == "|z| >= 2")]
        for rung in RL.values():
            e = d[d.rung == rung]; ax.plot(e["recall %"], e["precision %"], marker="o", color=RC[rung], ms=5 if sl else 2, label=rung)
        s1 = d[d.rung.str.startswith("Stage 1")].iloc[0]; ax.plot([s1["recall %"]], [s1["precision %"]], "D", color=INK, ms=8 if sl else 3, label="Stage 1 list"); ax.axhline(s1["base rate % (all pairs)"], color=GR, ls="--", lw=1 if sl else 0.5)
        ax.set_title(sp.split(" (")[0].replace("dev", "Development TFs").replace("test", "Test TFs"), loc="left"); ax.set_xlabel("Recall (% of |z| ≥ 2 targets)"); ax.set_ylabel("Precision (%)")
    axs[0].legend(frameon=False, fontsize=9 if sl else 4.2, loc="upper right")
    d = DIR[DIR.label == "|z| >= 2"]; labs = list(d.model.unique()); short = {m: m.replace("baseline: ", "").replace(" (uses that TF's labels)", "*").replace("TF's own majority direction", "TF majority").replace("TF's unlinked-responder majority", "Unlinked majority").replace("dev-set majority", "Dev majority").replace("ABC + ATAC + ChromHMM + H3K27ac", "+ ATAC + ChromHMM + K27ac").replace("ABC + ATAC + ChromHMM", "+ ATAC + ChromHMM").replace("ABC + ChromHMM", "+ ChromHMM") for m in labs}
    x = np.arange(len(labs)); w_ = 0.38
    for k, (sp, col) in enumerate(zip(SPL, ("#7A7A7A", INK))):
        e = d[d.split == sp].set_index("model").reindex(labs); axs[2].bar(x + (k - 0.5) * w_, e["correct %"], width=w_, color=[RC.get(m, "#BDBDBD") for m in labs], edgecolor=col, lw=1.2 if sl else 0.4, hatch=None if k == 0 else "///", label=sp.split(" (")[0])
    axs[2].set_xticks(x); axs[2].set_xticklabels([short[m] for m in labs], rotation=40, ha="right", fontsize=9 if sl else 4.5); axs[2].set_ylabel("Direction called correctly (%)"); axs[2].set_ylim(40, 100); axs[2].legend(frameon=False, fontsize=9 if sl else 4.5); axs[2].set_title("Up vs down, |z| ≥ 2", loc="left")
    save(fig, f"stage2_without_rnaseq_{mode}")
pd.set_option("display.width", 400); pd.set_option("display.max_columns", 40); pd.set_option("display.max_rows", 600)
print(RESP.round(2).to_string(index=False)); print(PTS.round(2).to_string(index=False)); print(DIR.round(2).to_string(index=False))
print(CURV.pivot_table(index=["split", "label", "recall %"], columns="rung", values="precision %").round(2).to_string()); print("done")
