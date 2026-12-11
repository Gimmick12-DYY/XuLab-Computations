#!/usr/bin/env python
"""Round 24f (round13/SPEC24.md 6): opposite direction with OUR IMPUTED data on the 11,238 shared regions. Per region and TF
the imputed Mdrop5 value (fraction of cells; max over the 1 kb bins the region covers; masked bins left out), each TF scaled
to mean 1 over the shared regions; score = log2((TF + 0.05) / (mean of the other 5 + 0.05)). Candidates = score > 0; a region
with score > 0 for >1 TF goes to the highest score; top N per TF (N = 500 main, 1,000 variant). Tornado as r24e (rows on our raw summit of the TF, then
ChIP summit, then midpoint): bulk ChIP/input, our raw, our imputed; bulk ChIP own-block diagonal p is the main readout."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

import r24e_tornado as E
from r13_common import imp_setup
from r14_variants import INP, TFS

R = E.R; I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]
base = np.array([off[x][0] for x in R.chrom.values]); lo = base + R.start.values // 1000; hi = base + (R.end.values - 1) // 1000; span = hi - lo
M = sp.load_npz(INP / "imp79_mdrop5.npz").tocsr(); V = np.full((len(R), 6), np.nan)
for i, t in enumerate(TFS):
    k = I["tf79"].index(t); v = np.where(fmask, M[k].toarray().ravel() / I["ncell"][k], np.nan)
    W = np.stack([np.where(j <= span, v[np.clip(lo + j, 0, N - 1)], np.nan) for j in range(span.max() + 1)], 1)
    with np.errstate(all="ignore"):
        V[:, i] = np.nanmax(np.where(np.isnan(W), -np.inf, W), 1)
V[~np.isfinite(V)] = np.nan
ok = ~np.isnan(V).any(1); Vn = V / np.nanmean(V[ok], 0)
S = np.full((len(R), 6), np.nan)
for i in range(6):
    S[:, i] = np.log2((Vn[:, i] + .05) / (np.delete(Vn, i, 1).mean(1) + .05))
S[~ok] = np.nan
Sf = np.nan_to_num(S, nan=-9); cand = Sf > 0; own = np.where(cand, Sf, -np.inf).argmax(1)
E.say(f"shared regions {len(R)}, with imputed values for all 6 TFs {ok.sum()}")
E.say("regions per TF by score margin\n" + pd.DataFrame({f"score>{m}": (Sf > m).sum(0) for m in (0, .5, 1, 2)}, index=TFS).to_string())
NN, summ = [], []
for N_, name in ((500, "imputeddiff"), (1000, "imputeddiff_top1000")):
    rows = []
    for b, t in enumerate(TFS):
        k = np.flatnonzero(cand.any(1) & (own == b)); k = k[np.argsort(-Sf[k, b], kind="stable")][:N_]
        s1, s2 = R[f"raw_summit_{t}"].values[k], R[f"chip_summit_{t}"].values[k]; mid = ((R.start.values[k] + R.end.values[k]) // 2).astype(float)
        sm = np.where(np.isnan(s1), np.where(np.isnan(s2), mid, s2), s1).astype(np.int64)
        rows.append(pd.DataFrame({"block": b, "chrom": R.chrom.values[k], "summit": sm, "region": R.id.values[k], "padj": np.nan, "lfc": S[k, b]}))
        NN.append(dict(rows=name, TF=t, score_gt0=int(cand[:, b].sum()), assigned=int((cand.any(1) & (own == b)).sum()), used=len(k),
                       min_log2FC_used=float(Sf[k, b].min()) if len(k) else np.nan, median_log2FC_used=float(np.median(Sf[k, b])) if len(k) else np.nan,
                       centred_on_own_raw_summit=int((~np.isnan(s1)).sum())))
    rows.append(E.CTRL); Rw = pd.concat(rows, ignore_index=True)
    E.run(name, Rw, f"Round 24 opposite, imputed: top {N_} imputed-differential shared regions per TF (imputed TF vs mean of other 5, log2)", True, summ)
pd.DataFrame(NN).to_csv(E.O24 / "r24f_hits.tsv", sep="\t", index=False); E.say(pd.DataFrame(NN).to_string(index=False))
pd.DataFrame(summ).to_csv(E.O24 / "r24f_summary.tsv", sep="\t", index=False, float_format="%.4f"); E.say(pd.DataFrame(summ).to_string(index=False))
(E.O24 / "r24f_log.txt").write_text("\n".join(E.LOG)); E.say("done")
