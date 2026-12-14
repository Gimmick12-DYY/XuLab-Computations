# m76 (SPEC.md) heatmaps from out/matrix.npz: predicted (rows) vs actual (columns) knockdown response, linked genes, raw and double-centred.
import os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.spatial.distance import squareform
R = "/work/users/d/y/dyy12/XuLab/regulatome"; B = f"{R}/m76_stage2_prediction_matrix"; PL = f"{B}/plots"; os.makedirs(PL, exist_ok=True)
D = np.load(f"{B}/out/matrix.npz", allow_pickle=True); F = np.load(f"{R}/m64_stage2_ml/out/features.npz", allow_pickle=True); TR, TC, RI = D["rows"].astype(str), D["cols"].astype(str), D["row_index"]; g = F["OK"].all(0); Z = np.nan_to_num(F["Z"])[:, g]
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans"], "svg.fonttype": "none", "pdf.fonttype": 42, "axes.unicode_minus": False}); CM = LinearSegmentedColormap.from_list("du", ["#3B6FB6", "#FFFFFF", "#C8553D"]); CM.set_bad("#DDDDDD")
def order(ix):
    d = 1 - np.corrcoef(Z[ix]); np.fill_diagonal(d, 0); d = squareform((d + d.T) / 2, checks=False); return np.array(ix)[leaves_list(optimal_leaf_ordering(linkage(d, "average"), d))]
O1 = order(RI); O2 = order(np.setdiff1d(np.arange(len(TC)), RI)); CO = np.r_[O1, O2]; pos = {t: k for k, t in enumerate(TR)}; RO = np.array([pos[TC[i]] for i in O1])
dc = lambda M: M - np.nanmean(M, 1, keepdims=True) - np.nanmean(M, 0, keepdims=True) + np.nanmean(M)
up = lambda A: np.ceil(np.nanpercentile(np.abs(A), 98) * 50) / 50
SZ = {"slide": dict(w=24, h=11, lab=10, fs=20, tk=16, lw=1.4), "paper": dict(w=17, h=7.9, lab=7, fs=12, tk=10, lw=0.9)}
for v, nm in (("P1_linked", "predicted_vs_actual_matrix"), ("P3_linked", "predicted_vs_actual_matrix_P3"), ("P2top10_linked", "predicted_vs_actual_matrix_P2_top10"), ("P2top25_linked", "predicted_vs_actual_matrix_P2_top25")):
    for mode, S in SZ.items():
        fig, ax = plt.subplots(1, 2, figsize=(S["w"], S["h"])); fig.subplots_adjust(left=0.06, right=0.96, bottom=0.13, top=0.95, wspace=0.17)
        for a, A, t in ((ax[0], D[v], "Raw"), (ax[1], dc(D[v]), "Double-centred")):
            M = A[RO][:, CO]; m = up(M); im = a.imshow(np.ma.masked_invalid(M), cmap=CM, vmin=-m, vmax=m, aspect="equal", interpolation="nearest")
            for k in range(len(RO)): a.add_patch(plt.Rectangle((k - .5, k - .5), 1, 1, fill=False, ec="k", lw=S["lw"]))
            a.axvline(len(RO) - .5, color="k", lw=S["lw"]); a.set_xticks(range(len(CO))); a.set_xticklabels(TC[CO], rotation=90, fontsize=S["lab"]); a.set_yticks(range(len(RO))); a.set_yticklabels(TR[RO], fontsize=S["lab"]); a.tick_params(length=0, pad=2)
            a.set_title(t, fontsize=S["fs"]); a.set_xlabel("Actual: knockdown of TF", fontsize=S["fs"])
            if t == "Raw": a.set_ylabel("Predicted: response to knockdown of TF", fontsize=S["fs"])
            c = fig.colorbar(im, ax=a, fraction=0.02, pad=0.012, shrink=0.5); c.ax.tick_params(labelsize=S["tk"]); c.set_label("Spearman rho" if v[:2] != "P2" else "Pearson r", fontsize=S["tk"]); c.set_ticks([-m, 0, m]); c.set_ticklabels([f"{-m:.2f}", "0", f"{m:.2f}"])
        for e in ("png", "pdf", "svg"): fig.savefig(f"{PL}/{nm}_{mode}.{e}", dpi=200)
        plt.close(fig)
print("plots done")
