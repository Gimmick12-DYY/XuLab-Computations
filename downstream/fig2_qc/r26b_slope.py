#!/usr/bin/env python
"""Round 26B (round13/SPEC26.md): does our signal rise with bulk ChIP fold change, for the matching TF only? 6x6 slopes over LFC quintiles."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import r24e_tornado as E
from r14_variants import TFS
from r26_common import cf, load, pairs, sites

O = E.O24.parent / "r26"; O.mkdir(exist_ok=True); R = sites(); c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values; n = len(R)
Q = np.concatenate([np.ceil(R.lfc[blk == b].rank(method="first") / (blk == b).sum() * 5).astype(int).values - 1 for b in range(6)])   # sites() is in block order
E.say(pd.DataFrame({"sites": np.bincount(blk), **{f"median LFC Q{q + 1}": [R.lfc[(blk == b) & (Q == q)].median() for b in range(6)] for q in range(5)}}, TFS).round(2).to_string())
CF = {k: np.zeros((79, 2, n)) for k in ("reads", "cells")}
for k, t in enumerate(E.TF79):
    r, cell, d = pairs(load(t)[0], c, s)
    for nm in CF:
        CF[nm][k] = cf(r, cell, d, n, nm == "cells")
ki = [E.TF79.index(t) for t in TFS]; x = np.arange(5) - 2.0; rg = np.random.default_rng(2626); RES, out = {}, []
for nm, X in CF.items():
    T = np.array([E.TOT[t] for t in E.TF79], float); A = np.stack([X[ki, 0], X[ki, 1]] + [np.stack([(X[:, z].sum(0) - X[k, z]) * T[k] / (T.sum() - T[k]) for k in ki]) for z in (0, 1)])   # 4 x 6 x sites
    Y = np.zeros((1001, 6, 6, 5))
    for j in range(6):
        for q in range(5):
            m = np.flatnonzero((blk == j) & (Q == q)); V = A[:, :, m].reshape(24, -1); w = np.vstack([np.ones(len(m)), rg.multinomial(len(m), np.full(len(m), 1 / len(m)), 1000)])
            Z = (w @ V.T).reshape(1001, 4, 6) + .5; Y[:, :, j, q] = np.log2(Z[:, 0] / Z[:, 1]) - np.log2(Z[:, 2] / Z[:, 3])
    SL = (Y @ x) / (x @ x); S0, bs = SL[0], SL[1:]; se = bs.std(0); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); RES[nm] = (Y, S0, lo, hi)
    al, nc = list(range(6)), list(range(1, 6)); fst = (bs.argmax(2) == np.arange(6)).mean(0); P = [E.chip_p(M, a) for M in (S0, S0 / se) for a in (al, nc)]
    E.say(f"[{nm}] slope per quintile (rows = our TF, cols = ChIP)\n{pd.DataFrame(S0, TFS, TFS).round(3).to_string()}\ndiagonal p {P[0]:.4f}, no CTCF {P[1]:.4f}; slope/SE p {P[2]:.4f}, no CTCF {P[3]:.4f}")
    for i, t in enumerate(TFS):
        for j, u in enumerate(TFS):
            out.append(dict(count=nm, our_TF=t, ChIP=u, slope=S0[i, j], lo=lo[i, j], hi=hi[i, j], rank_in_row=int(1 + (S0[i] > S0[i, j]).sum()), **({"own_first": fst[i]} if i == j else {}), **{f"Q{q + 1}": Y[0, i, j, q] for q in range(5)}))
D = pd.DataFrame(out); D.to_csv(O / "r26B_slopes.tsv", sep="\t", index=False, float_format="%.4f"); E.say(D[D.our_TF == D.ChIP].round(3).to_string(index=False))
Y, S0, lo, hi = RES["reads"]; P = [E.chip_p(S0, a) for a in (list(range(6)), list(range(1, 6)))]
fig = plt.figure(figsize=(13, 5.6)); ax = fig.add_axes([.07, .14, .36, .68]); v = np.abs(S0).max(); im = ax.imshow(S0, cmap="RdBu_r", vmin=-v, vmax=v)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{S0[i, j]:+.2f}\n[{lo[i, j]:+.2f}, {hi[i, j]:+.2f}]", ha="center", va="center", fontsize=6.5, color="white" if abs(S0[i, j]) > .6 * v else "black", fontweight="bold" if i == j else "normal")
ax.set_xticks(range(6), [f"{t}\n(n={(blk == j).sum():,})" for j, t in enumerate(TFS)], fontsize=7.5); ax.set_yticks(range(6), TFS, fontsize=8); ax.set_xlabel("Bulk ChIP: sites split into 5 groups by fold change", fontsize=8.5); ax.set_ylabel("Our TF (raw reads, vs 78-TF pool)", fontsize=8.5)
ax.set_title("Slope of our signal per fold-change group [95% CI]", fontsize=9); cb = fig.colorbar(im, cax=fig.add_axes([.44, .14, .01, .68])); cb.ax.tick_params(labelsize=7)
for i, t in enumerate(TFS):
    a = fig.add_axes([.53 + .165 * (i % 3), .54 - .4 * (i // 3), .125, .28]); L, H = np.percentile(Y[1:, i, i], [2.5, 97.5], axis=0)
    a.fill_between(range(1, 6), L, H, color="#b2182b", alpha=.2, lw=0); a.plot(range(1, 6), Y[0, i, i], "o-", color="#b2182b", ms=3, lw=1.3, label=f"our {t}")
    a.plot(range(1, 6), np.delete(Y[0, :, i], i, 0).mean(0), "o-", color="#777777", ms=3, lw=1, label="our other 5 TFs (mean)"); a.axhline(0, color="k", lw=.4); a.set_xticks(range(1, 6)); a.tick_params(labelsize=7); a.set_title(f"{t} ChIP sites", fontsize=8)
    if i % 3 == 0: a.set_ylabel("our signal (log2)", fontsize=7.5)
    if i > 2: a.set_xlabel("ChIP fold change, low to high", fontsize=7)
    if i == 0: a.legend(fontsize=5.5, frameon=False)
fig.suptitle(f"Round 26B: does our signal rise with ChIP fold change at the matching TF? Diagonal p {P[0]:.3f}, without CTCF {P[1]:.3f}", fontsize=10.5)
[fig.savefig(E.FIG / f"fig2_r26B_slope_6x6.{e}", dpi=200) for e in ("png", "pdf")]; (O / "r26B_log.txt").write_text("\n".join(E.LOG)); E.say("done")
