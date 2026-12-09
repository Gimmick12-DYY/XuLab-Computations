# m64 (SPEC.md): Stage 2 tables (precision / recall with list sizes) and precision-recall curves.
import sys, os, glob; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/figures_paletteC"); import regulome_palette as rp
B = "/work/users/d/y/dyy12/XuLab/regulatome/m64_stage2_ml"; O = f"{B}/out"; PL = f"{B}/plots"
LABEL = sys.argv[1] if len(sys.argv) > 1 else "z2"; SUF = "" if LABEL == "z2" else f"_{LABEL}"; LBL = {"z2": "|z| >= 2", "fc50i": "fold change 50 % (i): up >= 1.5x or down <= 0.5x", "fc50ii": "fold change 50 % (ii): up >= 1.5x or down <= 1/1.5x", "fc125_centred": "centred fold change: up >= 1.25x or down <= 1/1.25x after dividing by the TF median"}[LABEL]
F = np.load(f"{O}/features.npz", allow_pickle=True); TFS = F["tfs"].astype(str); OK = F["OK"]; Zf = np.nan_to_num(F["Z"]); FA = F["FA"]; LINK = (FA[:, :, 0] > 0) & OK
if LABEL == "z2": POS = OK & (np.abs(Zf) >= 2); UP = OK & (Zf >= 2); DN = OK & (Zf <= -2)
elif LABEL == "fc125_centred":
    _m = np.array([np.median(F["LFC"][i, OK[i]]) for i in range(OK.shape[0])]); LF = F["LFC"] - _m[:, None]; UP = OK & (LF >= np.log2(1.25)); DN = OK & (LF <= -np.log2(1.25)); POS = UP | DN; assert int(POS.sum()) == 98222
else:
    LF = F["LFC"]; UP = OK & (LF >= np.log2(1.5)); DN = OK & ((LF <= -1.0) if LABEL == "fc50i" else (LF <= -np.log2(1.5))); POS = UP | DN
SET = F["tf_set"].astype(str); NT, NG = OK.shape
SETS = {"dev (43 TFs)": SET == "development", "test (20 TFs)": SET == "heldout", "all 63 TFs": np.ones(NT, bool)}
LR = {"links": ["ABC", "ABC+R", "ABC+R+X", "R+X", "ABC+Rntc+X"], "allpairs": ["ABC", "ABC+R+X", "R+X"]}
LAB = {"ABC": "ABC features only", "ABC+R": "ABC + RNA-seq", "ABC+R+X": "ABC + RNA-seq + other external", "R+X": "RNA-seq + other external (no ABC)", "ABC+Rntc+X": "side check: ABC + NTC pseudo-bulk + other external"}
def load(frame, rung, model):
    d = np.load(f"{O}/pred_{frame}_{rung.replace('+', '_')}_{model}{SUF}.npz"); out = {}
    for k in ("dev_main", "dev_tf", "test"):
        M = np.full((NT, NG), np.nan); M[d["ti"], d["gj"]] = d[k]; out[k] = M
    return out
def row(sel_tf, kept, extra):
    T = POS[sel_tf].sum(); ib = (kept & POS)[sel_tf].sum(); n = kept[sel_tf].sum(); ibu = (kept & UP)[sel_tf].sum(); ibd = (kept & DN)[sel_tf].sum()
    pt = [(kept[i] & POS[i]).sum() / kept[i].sum() * 100 for i in np.flatnonzero(sel_tf) if kept[i].sum()]; rt = [(kept[i] & POS[i]).sum() / POS[i].sum() * 100 for i in np.flatnonzero(sel_tf) if kept[i].sum() and POS[i].sum()]
    return dict(extra, **{"TFs with a list": int((kept[sel_tf].sum(1) > 0).sum()), "list size (pairs)": int(n), "targets": int(T), "in both": int(ib), "precision %": 100 * ib / max(n, 1), "recall %": 100 * ib / T,
                          "per-TF median precision %": float(np.median(pt)) if pt else np.nan, "per-TF median recall %": float(np.median(rt)) if rt else np.nan,
                          "up: precision %": 100 * ibu / max(n, 1), "up: recall %": 100 * ibu / UP[sel_tf].sum(), "down: precision %": 100 * ibd / max(n, 1), "down: recall %": 100 * ibd / DN[sel_tf].sum()})
def keep_per_tf(S, base, frac):
    K = np.zeros((NT, NG), bool)
    for i in range(NT):
        g = np.flatnonzero(base[i] & np.isfinite(S[i]))
        if not len(g): continue
        k = int(np.ceil(frac * len(g))); K[i, g[np.argsort(-S[i, g], kind="stable")[:k]]] = True
    return K
def keep_pooled(S, base, sel_tf, n):
    M = base & sel_tf[:, None] & np.isfinite(S); v = np.where(M, S, -np.inf).ravel(); K = np.zeros(NT * NG, bool); K[np.argsort(-v, kind="stable")[:n]] = True; return K.reshape(NT, NG) & M
def keep_top_genes(S, base, N):
    K = np.zeros((NT, NG), bool)
    for i in range(NT):
        g = np.flatnonzero(base[i] & np.isfinite(S[i])); K[i, g[np.argsort(-S[i, g], kind="stable")[:N]]] = True
    return K
SPLITS = [("dev (43 TFs)", "dev_main", "cross-validated, TF x chromosome folds"), ("dev (43 TFs)", "dev_tf", "cross-validated, TF folds only (genes not held out)"), ("test (20 TFs)", "test", "test TFs, scored once")]
FR = [1.0, 0.75, 0.5, 0.25, 0.10]; rows = []
SIG = np.where(LINK, FA[:, :, 10], np.nan)
for sname, key, slab in SPLITS:
    sel = SETS[sname]; base = LINK & sel[:, None]
    rows.append(row(sel, base, {"frame": "Stage 1 links", "set": sname, "split": slab, "model": "-", "rung": "Stage 1 list (all links)", "keep": "100 % (all links)"}))
    for fr in FR[1:]: rows.append(row(sel, keep_per_tf(SIG, base, fr), {"frame": "Stage 1 links", "set": sname, "split": slab, "model": "unfitted", "rung": "Stage 1 order by strongest peak signalValue", "keep": f"top {int(fr * 100)} % per TF"}))
    for rung in LR["links"]:
        for model in ("lgb", "enet"):
            S = load("links", rung, model)[key]
            for fr in FR[1:]:
                rows.append(row(sel, keep_per_tf(S, base, fr), {"frame": "Stage 1 links", "set": sname, "split": slab, "model": "LightGBM" if model == "lgb" else "elastic-net logistic", "rung": LAB[rung], "keep": f"top {int(fr * 100)} % per TF"}))
                rows.append(row(sel, keep_pooled(S, base, sel, int(np.ceil(fr * base.sum()))), {"frame": "Stage 1 links", "set": sname, "split": slab, "model": "LightGBM" if model == "lgb" else "elastic-net logistic", "rung": LAB[rung], "keep": f"top {int(fr * 100)} % pooled over TFs"}))
    allb = OK & sel[:, None]; n1 = int(base.sum()); n2 = int(POS[sel].sum())
    for rung in LR["allpairs"]:
        for model in ("lgb", "enet"):
            S = load("allpairs", rung, model)[key]; mm = "LightGBM" if model == "lgb" else "elastic-net logistic"
            rows.append(row(sel, keep_pooled(S, allb, sel, n1), {"frame": "all TF x gene pairs", "set": sname, "split": slab, "model": mm, "rung": LAB[rung], "keep": f"top {n1:,} pairs (= Stage 1 list size)"}))
            rows.append(row(sel, keep_pooled(S, allb, sel, n2), {"frame": "all TF x gene pairs", "set": sname, "split": slab, "model": mm, "rung": LAB[rung], "keep": f"top {n2:,} pairs (= number of targets)"}))
            rows.append(row(sel, keep_top_genes(S, allb, 2196), {"frame": "all TF x gene pairs", "set": sname, "split": slab, "model": mm, "rung": LAB[rung], "keep": "top 2,196 genes per TF"}))
    rows.append({"frame": "reference", "set": sname, "split": slab, "rung": "share of all TF x gene pairs that are targets", "precision %": 100 * POS[sel].sum() / OK[sel].sum()})
    rows.append({"frame": "reference", "set": sname, "split": slab, "rung": "share of all TF x gene pairs that are linked (Stage 1)", "precision %": 100 * LINK[sel].sum() / OK[sel].sum()})
    print(sname, slab, "done", flush=True)
LD = pd.DataFrame(rows)
# summary: Stage 1 links frame, LightGBM, per-TF keep, main split + test
SM = LD[(LD.frame.isin(["Stage 1 links", "reference"])) & (LD.split != "cross-validated, TF folds only (genes not held out)") & (LD.model.isin(["-", "LightGBM", "unfitted"])) & (~LD.keep.fillna("").str.contains("pooled")) & (~LD.rung.str.startswith("side check"))]
SM = SM[["set", "rung", "keep", "list size (pairs)", "in both", "precision %", "recall %", "per-TF median precision %", "per-TF median recall %"]]
# per TF: Stage 1 and ABC + R + X LightGBM top 50 % per TF (main split for dev, test split for test)
PT = []
S_dev = load("links", "ABC+R+X", "lgb"); 
for i, t in enumerate(TFS):
    S = S_dev["test"] if SET[i] == "heldout" else S_dev["dev_main"]; g = np.flatnonzero(LINK[i]); k50 = keep_per_tf(S, LINK & (np.arange(NT) == i)[:, None], 0.5)[i]
    PT.append({"TF": t, "set": "test" if SET[i] == "heldout" else "dev", "peaks (q <= 0.05)": int(F["npk"][i]), "Stage 1 links": len(g), "targets": int(POS[i].sum()), "Stage 1 in both": int((LINK[i] & POS[i]).sum()),
               "Stage 1 precision %": 100 * (LINK[i] & POS[i]).sum() / len(g) if len(g) else np.nan, "Stage 1 recall %": 100 * (LINK[i] & POS[i]).sum() / max(POS[i].sum(), 1),
               "model top 50 %: kept": int(k50.sum()), "model top 50 %: in both": int((k50 & POS[i]).sum()), "model top 50 %: precision %": 100 * (k50 & POS[i]).sum() / k50.sum() if k50.sum() else np.nan, "model top 50 %: recall %": 100 * (k50 & POS[i]).sum() / max(POS[i].sum(), 1)})
PT = pd.DataFrame(PT)
NOTES = ["Stage 2 (m64 SPEC.md): a model scores Stage 1 ABC links (lab MACS2 peaks q <= 0.05, promoter + ABC + 10 kb) using the ABC link features, external bulk HEK293T RNA-seq and other external data; label = Perturb-seq |z| >= 2 (own gene removed).",
         "ABC features: link type (own promoter / distal ABC element / 10 kb window), number of bound ABC elements, peaks within 10 kb, ABC score sum and max, distances to the TSS, peak signalValue (max, sum), -log10 q (max), signalValue x ABC (max).",
         "RNA-seq: GEO GSE197081 + GSE135505 wild-type HEK293T (4 samples), log2(TPM + 1), of the gene and of the TF. Side check: NTC pseudo-bulk from the Perturb-seq itself. Other external: promoter ATAC and H3K27ac, CpG promoter, ABC/Hi-C summary, ChromHMM, loop anchor, gene length, distance to the nearest other TSS.",
         "No motif, coordinated binding or co-binding features (Stage 3).",
         "Dev = 43 split_v1 development TFs, cross-validated: each prediction from a model that saw neither the TF (5 TF folds) nor the chromosome (5 chromosome folds); 'TF folds only' keeps all genes in training. Test = 20 split_v1 held-out TFs, scored once with the ladder fixed in SPEC.md.",
         "Keep top X % per TF: each TF keeps the top X % of its own Stage 1 links by model score. Precision = in both / list size; recall = in both / all |z| >= 2 targets of the TFs in the set (TFs without Stage 1 links included). Per-TF medians over TFs with a list.",
         "TFs without any Stage 1 link (%d of 63: %s) contribute nothing to the Stage 1 links frame but their targets count in recall." % (int((LINK.sum(1) == 0).sum()), ", ".join(TFS[LINK.sum(1) == 0])),
         "All TF x gene pairs frame: the same features with link = no and ABC features empty for non-links; top N pairs pooled over the TFs of the set.",
         "LightGBM fixed settings (no grid), early stopping on an inner validation TF fold; elastic-net logistic as linear reference."]
NOTES.insert(0, f"Label (Perturb-seq targets) in this file: {LBL}.")
OUTX = f"{O}/stage2_ml_precision_recall{SUF}.xlsx"
with pd.ExcelWriter(OUTX) as w:
    SM.to_excel(w, sheet_name="summary", index=False); PT.to_excel(w, sheet_name="per_TF", index=False); LD.to_excel(w, sheet_name="ladder", index=False); pd.DataFrame({"note": NOTES}).to_excel(w, sheet_name="notes", index=False)
# curves
def curve(S, base, sel):
    fr = np.r_[np.linspace(0.01, 1, 100)]; out = []
    for f in fr:
        K = keep_per_tf(S, base, f); ib = (K & POS)[sel].sum(); out.append((100 * ib / POS[sel].sum(), 100 * ib / K[sel].sum()))
    return np.array(out)
CUR = {}
for sname, key in (("dev (43 TFs)", "dev_main"), ("test (20 TFs)", "test")):
    sel = SETS[sname]; base = LINK & sel[:, None]; CUR[sname] = {"Stage 1 order by peak signalValue": curve(SIG, base, sel)}
    for rung in ["ABC", "ABC+R+X", "R+X"]: CUR[sname][LAB[rung]] = curve(load("links", rung, "lgb")[key], base, sel)
    ib = (base & POS)[sel].sum(); CUR[sname]["stage1"] = (100 * ib / POS[sel].sum(), 100 * ib / base[sel].sum())
COL = {"Stage 1 order by peak signalValue": "#8C8C8C", LAB["ABC"]: "#D98C1F", LAB["ABC+R+X"]: "#B83A2E", LAB["R+X"]: "#2C7A6B"}
for mode in ("slide", "paper"):
    Pp = rp.use(); sl = mode == "slide"
    if sl: plt.rcParams.update({"font.size": 14, "axes.labelsize": 14, "axes.titlesize": 14, "xtick.labelsize": 13, "ytick.labelsize": 13, "legend.fontsize": 12, "axes.linewidth": 0.9, "lines.linewidth": 2.0})
    fig, axs = plt.subplots(1, 2, figsize=(12.9, 5.6) if sl else (7.2, 3.0), sharey=False); fig.subplots_adjust(left=0.07, right=0.99, bottom=0.13, top=0.9, wspace=0.08)
    for ax, sname in zip(axs, CUR):
        for k, c in COL.items():
            a = CUR[sname][k]; ax.plot(a[:, 0], a[:, 1], color=c, ls="--" if k.startswith("Stage 1") else "-", label=k)
        r_, p_ = CUR[sname]["stage1"]; ax.plot([r_], [p_], "o", color=Pp.neutral.ink, ms=9 if sl else 4, zorder=5); ax.annotate(f"Stage 1 list\n{p_:.1f} % / {r_:.1f} %", (r_, p_), xytext=(-10, -34), textcoords="offset points", ha="right", fontsize=12 if sl else 6)
        ax.set_xlabel("recall (% of |z| ≥ 2 targets)" if LABEL == "z2" else "recall (% of fold-change targets)"); ax.set_title(sname.replace("dev", "development TFs, cross-validated").replace("test (20 TFs)", "test TFs (20), scored once"), loc="left")
        ax.set_xlim(0, None); ax.set_ylim(0, 1.08 * max(np.nanmax(CUR[sname][k][:, 1]) for k in COL))
    axs[0].set_ylabel("precision (% of kept links)"); axs[0].legend(loc="upper right")
    os.makedirs(PL, exist_ok=True)
    for ext in ("png", "pdf", "svg"): fig.savefig(f"{PL}/stage2_precision_recall_curve{SUF}_{mode}.{ext}", dpi=300 if sl else 600)
    plt.close(fig)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20); pd.set_option("display.max_rows", 500)
print(SM.round(2).to_string(index=False)); print("done")
