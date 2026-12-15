# m84 (SPEC.md, "ChIP-seq ABC per TF"): per-TF precision and recall of ChIP-seq ABC, Binding-BC and old ABC for the 19 TFs with HEK293 / HEK293T ChIP; pooled and swap numbers in subsets.
import sys; sys.path.insert(0, "/work/users/d/y/dyy12/envs/pptx_pydeps")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager
R = "/work/users/d/y/dyy12/XuLab/regulatome"; O = f"{R}/m84_redo/out/three_models"; W = f"{O}/per_tf_precision_recall_three_models.xlsx"
_s = open(f"{R}/m84_redo/m84_three_models.py").read(); import re, os, glob
for f in glob.glob("/work/users/d/y/dyy12/**/[Aa]rial*.ttf", recursive=False) + glob.glob(os.path.expanduser("~/.fonts/*rial*.ttf")): font_manager.fontManager.addfont(f)
for l in _s.split("\n"):
    if "addfont" in l: exec(l.strip())
plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
M8 = np.load(f"{R}/m82_all_cell_benchmark/out/benchmark_all_cells.npz", allow_pickle=True); TF = list(M8["tfs"].astype(str)); OK = M8["OK"]; T2 = OK & (np.abs(np.nan_to_num(M8["Z"])) >= 2); L = np.load(f"{R}/m85_weak_signal/out/hg38_fix/chip_abc_lists.npz", allow_pickle=True); assert (L["genes"].astype(str) == M8["genes"].astype(str)).all()
def keep(d): z = np.load(f"{R}/m84_redo/out/{d}/keep.npz", allow_pickle=True); t = list(z["tfs"].astype(str)); return {x: z["keep"][t.index(x)] > 0 for x in TF if x in t}
OWN, CUR = keep("own_top1000"), keep("current_top1000"); K = {v: {k.split("|")[1]: L[k] for k in L.files if k.startswith(v)} for v in ("a1", "a2", "a3", "b")}; A, B = sorted(K["a3"]), sorted(K["b"]); T19 = A + B
V = {"ChIP-seq ABC": {**K["a3"], **K["b"]}, "Binding-BC": {t: OWN[t] for t in T19}, "Old ABC": {t: CUR[t] for t in T19}, "ChIP reads on our elements + peak strength": {**K["a2"], **K["b"]}, "ChIP reads on ChIP peaks + peak strength": {**K["a1"], **K["b"]}}
GOOD = ["CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777", "ZNF282", "FOXK1", "MBD3", "RBPJ", "ZNF143", "ZNF768"]; SUB = {"19 TFs": T19, "18 TFs, without CTCF": [t for t in T19 if t != "CTCF"], "11 TFs, 25 % or more of ChIP peaks in ATAC": GOOD, "10 of these, without CTCF": [t for t in GOOD if t != "CTCF"], "8 other TFs": [t for t in T19 if t not in GOOD], "6 TFs with ChIP reads": A}
P = []
for sn, S in SUB.items():
    for v, D in V.items():
        ts = [t for t in S if (D[t] & OK[TF.index(t)]).any()]; ix = [TF.index(t) for t in ts]; H = np.array([[(D[a] & OK[j] & T2[j]).sum() for j in ix] for a in ts], float); n = np.array([(D[t] & OK[j]).sum() for t, j in zip(ts, ix)]); e = sum(n[i] * T2[j].sum() / OK[j].sum() for i, j in enumerate(ix)); rng = np.random.default_rng(20261214); z = np.array([H[np.arange(len(ts)), rng.permutation(len(ts))].sum() for _ in range(10000)]); tr = np.trace(H)
        P.append(dict(TFs=sn, model=v, with_list=len(ts), genes=int(n.sum()), targets=int(sum(T2[TF.index(t)].sum() for t in S)), hits=int(tr), precision=100 * tr / n.sum(), recall=100 * tr / sum(T2[TF.index(t)].sum() for t in S), real_over_random=tr / e, real_over_swapped=tr / z.mean(), p=(1 + (z >= tr).sum()) / 10001))
Q = []
for t in T19:
    j = TF.index(t); r = dict(TF=t, targets=int(T2[j].sum()), base=100 * T2[j].sum() / OK[j].sum())
    for v in list(V)[:3]: D = V[v]; n = int((D[t] & OK[j]).sum()); h = int((D[t] & T2[j]).sum()); o = [(D[u] & T2[j]).sum() / max((D[u] & OK[j]).sum(), 1) for u in T19 if u != t and D[u].any()]; r.update({f"{v} genes": n, f"{v} hits": h, f"{v} precision %": 100 * h / n if n else np.nan, f"{v} recall %": 100 * h / T2[j].sum(), f"{v} hits expected from the other TFs' lists": n * float(np.mean(o))})
    Q.append(r)
P, Q = pd.DataFrame(P), pd.DataFrame(Q).sort_values("ChIP-seq ABC precision %", ascending=False, kind="stable").reset_index(drop=True); print("@@POOLED"); print(P.round(3).to_csv(sep="|", index=False)); print("@@PER_TF"); print(Q.round(2).to_csv(sep="|", index=False))
f, ax = plt.subplots(1, 2, figsize=(4.4, 7.4), sharey=True); y = np.arange(len(Q)); C = [("Old ABC", "#9A9A9A"), ("Binding-BC", "#D98C1F"), ("ChIP-seq ABC", "#2E7D5B")]; h = .78 / 3
for x, m, t, lim in zip(ax, ("precision %", "recall %"), ("Precision (%)", "Recall (%)"), (35, 17)):
    for k, (v, c) in enumerate(C): x.barh(y + (k - 1) * h, Q[f"{v} {m}"].fillna(0), h, color=c, lw=0, label=v)
    x.set_xlim(0, lim); x.set_xlabel(t, fontsize=11); x.tick_params(axis="x", labelsize=9, width=.7, length=3); x.tick_params(axis="y", length=0); [s.set_linewidth(.7) for s in x.spines.values()]; x.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
ax[0].set_yticks(y, Q.TF, fontsize=9); ax[0].set_ylim(len(Q) - .4, -.6); a, b = ax[1].get_legend_handles_labels(); f.legend(a, b, frameon=False, fontsize=9, loc="upper center", ncol=3, columnspacing=1, handlelength=1.2, bbox_to_anchor=(.55, 1.0)); f.subplots_adjust(left=.165, right=.97, top=.955, bottom=.075, wspace=.1); D_ = glob.glob(f"{O}/**/per_tf_precision_recall_old_abc_vertical.png", recursive=True)[0]; fn = os.path.dirname(D_) + "/per_tf_precision_recall_chip_seq_abc_vertical.png"; f.savefig(fn, dpi=300); print("figure", fn)
with pd.ExcelWriter(W, engine="openpyxl", mode="a", if_sheet_exists="replace") as w: Q.to_excel(w, sheet_name="chip_seq_abc_per_TF", index=False); P.to_excel(w, sheet_name="chip_seq_abc_pooled", index=False)
print("done")
