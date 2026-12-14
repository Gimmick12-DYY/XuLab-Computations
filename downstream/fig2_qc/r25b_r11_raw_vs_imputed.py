#!/usr/bin/env python
"""Round 25b (round13/SPEC25.md A): round 11 ChIP DESeq2 sets (no overlap with our peaks), our raw vs imputed; own-vs-other enrichment."""
import numpy as np
import pandas as pd

import r24e_tornado as E
from r11_common import O11
from r14_variants import SD, TFS

E.PREFIX = "fig2_tornado_"; 
Rg = pd.read_csv(O11 / "regions.tsv", sep="\t"); rows = []
for b, t in enumerate(TFS):   # same selection as r11t_tornado.py
    d = pd.read_csv(O11 / f"deseq2_{t}.tsv.gz", sep="\t"); k = np.flatnonzero((np.nan_to_num(d.padj.values, nan=1) < .05) & (d.lfc.values > 1) & (Rg[f"summit_{t}"].values >= 0))
    k = k[np.argsort(-d.lfc.values[k], kind="stable")][:1000]
    rows.append(pd.DataFrame({"block": b, "chrom": Rg.chrom.values[k], "summit": Rg[f"summit_{t}"].values[k].astype(np.int64), "region": Rg.id.values[k], "padj": d.padj.values[k], "lfc": d.lfc.values[k]}))
assert sum(map(len, rows)) == len(np.load(SD / "tornado_chipdeseq2.npz")["block"])
R = pd.concat(rows + [E.CTRL], ignore_index=True)
summ = []; ret = E.run("r11_raw_vs_imputed", R, "Round 11 ChIP DESeq2 sites (all ChIP peaks, not filtered by our peaks): our raw vs imputed", True, summ)
blk = ret["blk"]; keep = np.flatnonzero(blk < 6); lab = blk[keep]; out = []
for nm in ("raw", "imputed"):
    *A, eps = ret[nm]; A = [a[:, keep] for a in A]

    def enr(l):
        T = [np.stack([np.bincount(l, a[i], 6) for i in range(6)]) + eps for a in A]; Sc = np.log2(T[0] / T[1]) - np.log2(T[2] / T[3])
        return np.array([Sc[i, i] - np.delete(Sc[i], i).mean() for i in range(6)])
    o = enr(lab); r = np.random.default_rng(2511); Z = np.array([enr(r.permutation(lab)) for _ in range(1000)])
    for i, t in enumerate(TFS):
        out.append(dict(tracks=nm, TF=t, n=int((lab == i).sum()), own_minus_other_log2=o[i], perm_p=(1 + (Z[:, i] >= o[i]).sum()) / 1001))
    out.append(dict(tracks=nm, TF="mean of 6", n=len(lab), own_minus_other_log2=o.mean(), perm_p=(1 + (Z.mean(1) >= o.mean()).sum()) / 1001))
T = pd.DataFrame(out); E.say(T.round(4).to_string(index=False)); T.to_csv(E.O24 / "r25b_enrichment.tsv", sep="\t", index=False, float_format="%.4f")
pd.DataFrame(summ).to_csv(E.O24 / "r25b_summary.tsv", sep="\t", index=False, float_format="%.4f"); (E.O24 / "r25b_log.txt").write_text("\n".join(E.LOG)); E.say("done")
