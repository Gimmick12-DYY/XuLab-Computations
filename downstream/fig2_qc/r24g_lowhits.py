#!/usr/bin/env python
"""Round 24g (round13/SPEC24.md 7): why our raw data has so few DESeq2 hits. Counts per region and cell group, counts at the
CTCF hits, hits at looser cutoffs, pooled binomial test (TF vs other 5, read counts and one-read-per-cell counts), reads per cell."""
import numpy as np
import pandas as pd
from scipy.stats import binom
from fig2_common import OUT, TFS

pd.set_option("display.width", 250)
O = OUT / "round13" / "r24"; FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.{t}.bed.gz"
C = pd.read_csv(O / "counts_raw.tsv.gz", sep="\t"); R = pd.read_csv(O / "regions.tsv", sep="\t", usecols=["chrom", "start", "end"])
D = {t: pd.read_csv(O / f"deseq2_raw_{t}.tsv.gz", sep="\t") for t in TFS}
rows, S, U = [], {}, {}
for t in TFS:
    d = pd.read_csv(FR.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "s", "e", "bc", "st"])
    p = np.where(d.st.values == "+", d.s.values, d.e.values - 1); cells = np.sort(d.bc.unique())
    g = pd.Series(np.random.default_rng(2026).integers(0, 3, len(cells)), index=cells); reg = np.full(len(d), -1)
    for c, r in R.groupby("chrom"):
        m = np.flatnonzero(d.c.values == c); r = r.sort_values("start"); k = np.searchsorted(r.start.values, p[m], side="right") - 1
        ok = (k >= 0) & (p[m] < r.end.values[np.clip(k, 0, None)]); reg[m[ok]] = r.index.values[k[ok]]
    x = d.assign(reg=reg, p=p)[reg >= 0]; S[t] = np.bincount(x.reg, minlength=len(R))
    assert (S[t] == C[[f"{t}_grp{j}" for j in range(3)]].sum(axis=1).values).all()
    u = x.drop_duplicates(["bc", "reg"]); U[t] = np.bincount(u.reg, minlength=len(R))
    G = C[[f"{t}_grp{j}" for j in range(3)]].values; m_, v_ = G.mean(1), G.var(1, ddof=1)
    rows.append(dict(TF=t, cells=len(cells), cells_grp="/".join(map(str, g.value_counts().sort_index())), reads=len(d), in_regions="/".join(map(str, G.sum(0))),
                     mean=G.mean(), zero=(G == 0).mean(), ge1=(G >= 1).mean(), ge5=(G >= 5).mean(), var_over_mean=v_.mean() / m_.mean(),
                     cell_region_pairs=len(u), reads_per_cell_region=len(x) / len(u), same_cell_same_pos=1 - len(x.drop_duplicates(["bc", "c", "p", "st"])) / len(x)))
I = pd.DataFrame(rows); print(I.round(3).to_string(index=False))
h = (D["CTCF"].padj < .05) & (D["CTCF"].lfc > 1); print("\nCTCF hits", h.sum(), "baseMean quantiles", D["CTCF"].baseMean[h].quantile([0, .5, 1]).round(2).tolist())
print(pd.DataFrame({t: dict(median_reads=np.median(S[t][h]), mean_reads=S[t][h].mean(), mean_cells=U[t][h].mean(), mean_per_group=S[t][h].mean() / 3, all_regions_mean=S[t].mean()) for t in TFS}).T.round(2).to_string())
chip = pd.read_csv(O / "deseq2_chip_CTCF.tsv.gz", sep="\t"); print("CTCF hits also CTCF ChIP hits:", int((h & (chip.padj < .05) & (chip.lfc > 1)).sum()))
bh = lambda p: (lambda o, n: pd.Series(np.minimum.accumulate((p[o] * n / np.arange(1, n + 1))[::-1])[::-1], index=o).sort_index().values)(np.argsort(p), len(p))
out = []
for t in TFS:
    d = D[t]; r = dict(TF=t, tested=int(d.padj.notna().sum()), strict=int(((d.padj < .05) & (d.lfc > 1)).sum()), padj05_up=int(((d.padj < .05) & (d.lfc_mle > 0)).sum()),
                       padj05_mle1=int(((d.padj < .05) & (d.lfc_mle > 1)).sum()), padj10_lfc58=int(((d.padj < .1) & (d.lfc > .58)).sum()), padj10_up=int(((d.padj < .1) & (d.lfc_mle > 0)).sum()))
    for nm, Q in (("reads", S), ("cells", U)):
        a, b = Q[t], sum(Q[u] for u in TFS if u != t); ta, tb = a.sum(), b.sum(); q = bh(binom.sf(a - 1, a + b, ta / (ta + tb)))
        fc = ((a + .5) / ta) / ((b + .5) / tb); r[f"pooled_{nm}"] = int(((q < .05) & (fc > 2)).sum())
    out.append(r)
H = pd.DataFrame(out); print("\n" + H.to_string(index=False)); H.to_csv(O / "r24g_hits.tsv", sep="\t", index=False); I.to_csv(O / "r24g_counts.tsv", sep="\t", index=False)
pd.DataFrame({f"{t}_grp{j}": np.random.default_rng(7 + 10 * i + j).poisson((C[[f"{t}_grp{k}" for k in range(3)]].sum(axis=1) / 3).values) for i, t in enumerate(TFS) for j in range(3)}).to_csv(O / "counts_sim.tsv", sep="\t", index=False)
