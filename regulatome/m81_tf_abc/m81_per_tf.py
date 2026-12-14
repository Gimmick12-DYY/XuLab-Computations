# m81 amendment 10 (SPEC.md): precision and recall per TF, current links and the TF-specific versions, all cells.
import sys; MODE_ = sys.argv[1] if len(sys.argv) > 1 else "allcells"; sys.argv = ["x", MODE_]; s0 = open("/work/users/d/y/dyy12/XuLab/regulatome/m81_tf_abc/m81_eval.py").read(); exec(s0[:s0.index("def swaps(name):")])
DNB = MODE_ == "dn"; VV = {"own reads, own peaks": "E-peak A-own", "own reads, ATAC elements": "E-atac A-own", "own x H3K27ac, ATAC elements": "E-atac A-ownK27", "own x H3K27ac, own peaks": "E-peak A-ownK27"}
if DNB: b_ = str(np.load(f"{O}/eval_dn.npz", allow_pickle=True)["best"]); VV = {f"best denoised ({b_})": b_}
grp = np.where(BROAD, "broad", np.where(n1 == 0, "no current links", "other")); B_ = pd.DataFrame(dict(TF=TFS, set=np.where(SET == "development", "dev", "held out"), group=grp, targets=T[2].sum(1), tested=OK.sum(1), base=100 * T[2].sum(1) / OK.sum(1)))
def block(LS_):
    d = B_.copy()
    for nm, M in LS_.items():
        k, h = M.sum(1), (M & T[2]).sum(1); d[f"{nm} | links"], d[f"{nm} | in both"] = k, h; d[f"{nm} | precision"] = np.where(k > 0, 100 * h / np.maximum(k, 1), np.nan); d[f"{nm} | recall"] = np.where(k > 0, 100 * h / d.targets, np.nan)
        sw = np.array([np.mean([(M[i] & T[2][j]).sum() / max((M[i] & OK[j]).sum(), 1) for j in range(NT) if j != i]) for i in range(NT)]) * 100; d[f"{nm} | precision on other TFs"] = np.where(k > 0, sw, np.nan)
    return d
SAME = {"current ABC": L1} | {k: LI[f"{v}, top N"] & (n1 > 0)[:, None] for k, v in VV.items()}; D1 = block(SAME); KW = {k: v for k, v in LI.items() if k.startswith(b_ if DNB else "E-peak A-own,") and "share" in k}; OWNC = {("best denoised" if DNB else "own reads, own peaks"): (next(M for k, M in KW.items() if k.endswith("reads 5")) if not DNB or b_.endswith("A-ownxdn") else next(M for k, M in KW.items() if "Stage 1 rule" in k))}; D2 = block(OWNC)
def foot(d, LS_):
    r = []
    for nm, M in LS_.items(): k = M.any(1); p, c = d[f"{nm} | precision"], d[f"{nm} | recall"]; r.append(dict(version=nm, TFs=int(k.sum()), links=int(M.sum()), in_both=int((M & T[2]).sum()), pooled_precision=100 * (M & T[2]).sum() / M.sum(), pooled_recall=100 * (M & T[2]).sum() / T[2][k].sum(), pooled_base=100 * T[2][k].sum() / OK[k].sum(), median_precision=p.median(), median_recall=c.median(), median_base=d.base[k].median(), TFs_precision_above_base=int((p > d.base).sum()), TFs_precision_above_current=int((p > D1["current ABC | precision"]).sum()), TFs_below_current=int((p < D1["current ABC | precision"]).sum()), TFs_recall_above_current=int((c > D1["current ABC | recall"]).sum())))
    return pd.DataFrame(r)
F1, F2 = foot(D1, SAME), foot(D2, OWNC); print(F1.round(3).T.to_string()); print(F2.round(3).T.to_string()); W_ = f"{O}/tf_abc_per_tf_precision_recall{'_dn' if DNB else ''}.xlsx"
with pd.ExcelWriter(W_) as w:
    D1.to_excel(w, sheet_name="same_list_size", index=False); F1.to_excel(w, sheet_name="same_list_size", index=False, startrow=len(D1) + 3); D2.to_excel(w, sheet_name="own_cutoff", index=False); F2.to_excel(w, sheet_name="own_cutoff", index=False, startrow=len(D2) + 3)
    pd.DataFrame({"note": ["Target = |z| >= 2 in the all-cell Perturb-seq benchmark (77 TFs, 11,228 genes, own gene left out).", "Links = genes on the TF's list. In both = links that are targets. Precision = in both / links. Recall = in both / targets. Base = targets / tested genes.", "same_list_size: every version uses the current ABC list size of that TF; 8 TFs have no current links and are empty.", "own_cutoff: ABC share >= 0.02 and >= 5 own reads in the element.", "Precision on other TFs = the same list scored on each other TF's knockdown, mean.", "Groups: broad = the 10 broadly binding TFs; no current links = no q <= 0.05 peak links."]}).to_excel(w, sheet_name="notes", index=False)
c = [x for x in D1.columns if "other TFs" not in x]; print("@@SAME"); print(D1[c].round(2).to_csv(sep="\t", index=False)); c = [x for x in D2.columns if "other TFs" not in x]; print("@@OWN"); print(D2[c].round(2).to_csv(sep="\t", index=False))
if not DNB:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False}); q = D1[n1 > 0].sort_values("base", ascending=True).reset_index(drop=True); y = np.arange(len(q)); a_, b_ = "current ABC", "own reads, own peaks"
    X_ = pd.read_excel(f"{O}/tf_abc_per_tf_precision_recall_dn.xlsx", sheet_name="same_list_size", nrows=NT).set_index("TF"); c_ = [x for x in X_.columns if x.startswith("best denoised")]; q["dn | precision"], q["dn | recall"] = [X_[next(x for x in c_ if x.endswith("| " + k))].reindex(q.TF).values.astype(float) for k in ("precision", "recall")]; assert q["dn | recall"].notna().all()
    for mode, (w, h, fs, ft, ms) in {"slide": (13, 20, 16, 12, 30), "paper": (5.2, 9.2, 7, 5.2, 5)}.items():
        f, ax = plt.subplots(1, 2, figsize=(w, h), sharey=True); z = fs / 16
        for x, m, t in zip(ax, ("precision", "recall"), ("Precision (%)", "Recall (%)")):
            u, v, d = q[f"{a_} | {m}"], q[f"{b_} | {m}"], q[f"dn | {m}"]
            x.scatter(u, y + .26, s=ms, facecolors="white", edgecolors="#7A7A7A", lw=1.5 * z, zorder=3, label="Current ABC"); x.scatter(v, y, s=ms, c="#D98C1F", lw=0, zorder=4, label="Own-binding ABC"); x.scatter(d, y - .26, s=ms, c="#7FB2DE", lw=0, zorder=4, label="Denoised ATAC ABC")
            x.set_xlabel(t, fontsize=fs); x.tick_params(axis="x", labelsize=fs * .9, width=.8 * z, length=4 * z); x.tick_params(axis="y", labelsize=ft, length=0); x.set_ylim(-1, len(q)); x.set_xlim(-.02 * np.nanmax(np.r_[u, v, d]), None); [x.axhspan(k - .5, k + .5, color="#F6F6F6", lw=0, zorder=0) for k in y[::2]]; x.set_axisbelow(True)
        ax[0].set_yticks(y, q.TF); ax[0].legend(frameon=False, fontsize=fs * .9, loc="lower right"); f.tight_layout(); [f.savefig(f"{O}/../plots/tf_abc_per_tf_precision_recall_{mode}.{e}", dpi=200 if mode == "slide" else 600) for e in ("png", "pdf", "svg")]; plt.close(f)
print("done")
