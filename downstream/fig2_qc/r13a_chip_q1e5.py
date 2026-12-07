#!/usr/bin/env python
"""Round 13a (SPEC.md): round 11 ChIP-DESeq2 results at padj < 1e-5 and LFC > 1; tornado source exactly as r11t_tornado.py
(+ imputed). Writes source_data/tornado13_chipq1e5.npz and OUT/round13/a_*.tsv."""
import numpy as np
import pandas as pd
import pyBigWig

from r13_common import O13, OUT, SD, TFS, chip_prof, imp_prof, peak_flank, ranks, raw_prof, table

O11 = OUT / "round11_chipdeseq2"
Rg = pd.read_csv(O11 / "regions.tsv", sep="\t")
D = {t: pd.read_csv(O11 / f"deseq2_{t}.tsv.gz", sep="\t") for t in TFS}
n = []
for t in TFS:
    p = np.nan_to_num(D[t].padj.values, nan=1); l = D[t].lfc.values
    n.append(dict(ChIP=t, n_padj05_lfc1=int(((p < .05) & (l > 1)).sum()), n_padj1e5_lfc1=int(((p < 1e-5) & (l > 1)).sum()),
                  n_padj1e5_lfc1_with_summit=int(((p < 1e-5) & (l > 1) & (Rg[f"summit_{t}"].values >= 0)).sum())))
N = pd.DataFrame(n); N.to_csv(O13 / "a_n_differential.tsv", sep="\t", index=False); print(N.to_string(), flush=True)
rows = []
for b, t in enumerate(TFS):
    d = np.flatnonzero((np.nan_to_num(D[t].padj.values, nan=1) < 1e-5) & (D[t].lfc.values > 1) & (Rg[f"summit_{t}"].values >= 0))
    d = d[np.argsort(-D[t].lfc.values[d], kind="stable")][:1000]
    c, s = Rg.chrom.values[d], Rg[f"summit_{t}"].values[d].astype(int)
    bw = pyBigWig.open(str(OUT / "round6_diffpeaks/heatmaps/bw" / f"{t}.bw"))
    own = np.array([np.nan_to_num(bw.stats(ci, int(x - 250), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
    o = np.argsort(-own, kind="stable"); rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
R = pd.concat(rows, ignore_index=True); c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)
chip = chip_prof(c, s, 2000, 50); raw = raw_prof(c, s, 2000, 50); imp = imp_prof(c, s, 10)
NB = raw.shape[2]; ctr, fl = slice(NB // 2 - 2, NB // 2 + 2), np.r_[0:10, NB - 10:NB]
Mr = peak_flank(raw, blk, ctr, fl); Mi = peak_flank(imp, blk, [10], np.r_[0:3, 18:21])
for nm, M in (("raw", Mr), ("imputed", Mi)):
    T = table(M, [f"{t} (ours)" for t in TFS], [f"{t} block" for t in TFS]); T.to_csv(O13 / f"a_peakflank_{nm}.tsv", sep="\t", float_format="%.3f")
    print(nm, "peak/flank (ours x block)\n", T.round(2).to_string(), "\nown-block rank", ranks(M), flush=True)
np.savez_compressed(SD / "tornado13_chipq1e5.npz", tfs=np.array(TFS), block=blk, block_names=np.array([f"{t} ChIP-diff." for t in TFS]),
                    block_n=np.bincount(blk, minlength=6), chip=chip, raw=raw, imp=imp, chipW=2000, rawW=2000, impK=10)
print("rows", len(R), np.bincount(blk, minlength=6), "done")
