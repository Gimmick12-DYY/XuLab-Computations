# m46 Amendment 5: MdropTF (per-TF ATAC CPM cutoff = 5th percentile at the TF's top 5,000 lab summits) and Mdrop5 (0.0781542) masks.
import os
import numpy as np, pandas as pd, scipy.sparse as sp, scipy.io as sio
X = "/work/users/d/y/dyy12/XuLab"; U = f"{X}/unified/work"; V = "/vast/som/xujie_lab/TAGATG-293T/bigwig"; M = f"{X}/regulatome/m46_stage1_imputed"; W = f"{M}/work"; O = f"{M}/out"
reg = [l.strip() for l in open(f"{U}/nfya/impute/regions.tsv")]; R = pd.DataFrame({"c": [r.split(":")[0] for r in reg], "s": [int(r.split(":")[1].split("-")[0]) for r in reg]})
OFF = {c: (g.index.values[0], g.s.values[0], len(g)) for c, g in R.groupby("c", sort=False)}
def bidx(c, p):
    out = np.full(len(p), -1)
    for ch in np.unique(c):
        if ch not in OFF: continue
        i0, s0, n = OFF[ch]; mm = c == ch; k = (p[mm] - s0) // 1000; ok = (k >= 0) & (k < n); r = np.full(mm.sum(), -1); r[ok] = i0 + k[ok]; out[mm] = r
    return out
cpm = np.load(f"{U}/ctcf/impute_atac_cpm_drop5/bin_atac_mean_cpm.npy"); assert len(cpm) == len(R)
np.savez_compressed(f"{W}/masks_extra.npz", Mdrop5=cpm > 0.0781542)
TFS = sorted(d.upper() for d in os.listdir(U) if os.path.exists(f"{U}/{d}/impute/matrix_csr.npz.pre_openmask")); MTF, rows = {}, []
for t in TFS:
    P = pd.read_csv(f"{V}/macs2/TF.{t}/TF.{t}_peaks.narrowPeak", sep="\t", header=None, usecols=[0, 1, 6, 9], names=["c", "s", "sig", "off"]); P = P[P.sig.rank(ascending=False, method="first") <= 5000]
    b = bidx(P.c.values.astype(str), (P.s + P.off).values); b = b[b >= 0]; cut = float(np.quantile(cpm[b], 0.05)); mk = cpm > cut; MTF[t] = mk
    raw = sio.mmread(f"{U}/{t.lower()}/mm/matrix.mtx.gz").tocsr(); raw.data[:] = 1; pre = sp.load_npz(f"{U}/{t.lower()}/impute/matrix_csr.npz.pre_openmask").tocsr(); pre.data[:] = 1
    only = (pre - pre.multiply(raw)).tocsr(); only.eliminate_zeros(); orow = np.asarray(only.sum(1)).ravel()
    rows.append({"TF": t, "MdropTF cutoff (ATAC CPM)": cut, "bins kept": int(mk.sum()), "share of all 1 kb bins kept": mk.mean(), "imputed-only calls kept": int(orow[mk].sum()), "imputed-only calls total": int(orow.sum()),
                 "top-5,000 lab summits inside (about 95% by construction)": float(mk[b].mean()), "Mdrop5: bins kept": int((cpm > 0.0781542).sum()), "Mdrop5: imputed-only calls kept": int(orow[cpm > 0.0781542].sum()), "Mdrop5: top-5,000 lab summits inside": float((cpm[b] > 0.0781542).mean())})
    print(t, round(cut, 4), flush=True)
np.savez_compressed(f"{W}/masks_tf.npz", **MTF)
D = pd.DataFrame(rows); D.to_csv(f"{O}/17_mask_droptf.tsv", sep="\t", index=False, float_format="%.4g")
print(D.describe().T[["50%", "min", "max"]].round(4).to_string()); print("TFs with cutoff above 0.078:", int((D["MdropTF cutoff (ATAC CPM)"] > 0.0781542).sum()), "of", len(D))
print(D.set_index("TF").loc[["NRF1", "E4F1", "CTCF", "NFYA", "ZNF777", "MAZ", "ZNF503", "ZIC2"]].round(4).to_string()); print("done")
