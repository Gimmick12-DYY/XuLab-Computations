#!/usr/bin/env python
"""Round 26A (round13/SPEC26.md): round 11 ChIP sites, our raw data counted as cells instead of reads."""
import numpy as np
import pandas as pd

import r24e_tornado as E
from r14_variants import CTR, FL, TFS, hist
from r26_common import cf, load, pairs, sites

E.PREFIX = "fig2_r26A_"; O = E.O24.parent / "r26"; O.mkdir(exist_ok=True)
R = pd.concat([sites(1000), E.CTRL], ignore_index=True); c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int); n = len(R)
KEY = ("reads", "cells", "cells_filtered"); CF = {k: np.zeros((79, 2, n)) for k in KEY}; PRF = {k: np.zeros((79, n, 80), np.float32) for k in KEY[1:]}; TOT = {k: np.zeros(79) for k in KEY}; inf = []
for k, t in enumerate(E.TF79):
    F, tot = load(t); r, cell, d = pairs(F, c, s); assert tot.sum() == E.TOT[t]
    q = blk[r] < 6; nr = np.bincount(cell[q], minlength=len(tot)); pc = pd.Series(1, index=pd.MultiIndex.from_arrays([cell[q], r[q]])).groupby(level=[0, 1]).sum()
    top2 = pc.groupby(level=0).apply(lambda v: v.nlargest(2).sum()).reindex(range(len(tot)), fill_value=0).values
    heavy = tot > np.quantile(tot, .99); burst = (nr >= 5) & (top2 > nr / 2); bad = heavy | burst
    for nm in KEY:
        g = ~bad[cell] if nm == "cells_filtered" else np.ones(len(r), bool)
        CF[nm][k] = cf(r[g], cell[g], d[g], n, nm != "reads"); TOT[nm][k] = tot[~bad].sum() if nm == "cells_filtered" else tot.sum()
        if nm != "reads":
            b = (d[g] + 2000) // 50; u = np.unique(np.stack([r[g], b, cell[g]]), axis=1); np.add.at(PRF[nm][k], (u[0], u[1]), 1)
    if t in TFS:
        h = hist(E.FIVE[t], c, s); assert (h[:, CTR].sum(1) == CF["reads"][k, 0]).all() and (h[:, FL].sum(1) == CF["reads"][k, 1]).all()
        inf.append(dict(TF=t, cells=len(tot), heavy=int(heavy.sum()), bursty=int(burst.sum()), reads_dropped_pct=100 * tot[bad].sum() / tot.sum(), centre_reads=int(CF["reads"][k, 0][blk < 6].sum()),
                        centre_cells=int(CF["cells"][k, 0][blk < 6].sum()), centre_cells_filtered=int(CF["cells_filtered"][k, 0][blk < 6].sum())))
E.say(pd.DataFrame(inf).round(1).to_string(index=False))
idx = [np.flatnonzero(blk == b) for b in range(6)]; ki = [E.TF79.index(t) for t in TFS]; keep = np.flatnonzero(blk < 6); lab = blk[keep]; ST, out = {}, []
for nm in KEY:
    X, T = CF[nm], TOT[nm]; A = [X[ki, 0], X[ki, 1]] + [np.stack([(X[:, z].sum(0) - X[k, z]) * T[k] / (T.sum() - T[k]) for k in ki]) for z in (0, 1)]
    st = ST[nm] = E.stats(*A, idx, .5); B = [a[:, keep] for a in A]
    E.say(f"[{nm}] score (rows = our TF, cols = block)\n{pd.DataFrame(st['S0'], TFS, TFS).round(3).to_string()}\nown-first {st['first']}; own rank {st['rank']}; p {st['p']:.4f}, no CTCF {st['p_noCTCF']:.4f}")

    def enr(l):
        Z = [np.stack([np.bincount(l, a[i], 6) for i in range(6)]) + .5 for a in B]; Sc = np.log2(Z[0] / Z[1]) - np.log2(Z[2] / Z[3]); return np.array([Sc[i, i] - np.delete(Sc[i], i).mean() for i in range(6)])
    o = enr(lab); r_ = np.random.default_rng(2511); Z = np.array([enr(r_.permutation(lab)) for _ in range(1000)])
    for i, t in enumerate(TFS):
        out.append(dict(count=nm, TF=t, own_first=st["first"][t], own_rank=st["rank"][t], own_minus_other=o[i], perm_p=(1 + (Z[:, i] >= o[i]).sum()) / 1001, p=st["p"], p_noCTCF=st["p_noCTCF"]))
    out.append(dict(count=nm, TF="mean of 5 (no CTCF)", own_minus_other=o[1:].mean(), perm_p=(1 + (Z[:, 1:].mean(1) >= o[1:].mean()).sum()) / 1001))
T_ = pd.DataFrame(out); E.say(T_.round(4).to_string(index=False)); T_.to_csv(O / "r26A_summary.tsv", sep="\t", index=False, float_format="%.4f"); (O / "r26A_log.txt").write_text("\n".join(E.LOG))
CI, lb = E.chip_input(c, s, f"r26A"); lim = lambda a, q: (-np.nanpercentile(np.abs(a), q), np.nanpercentile(np.abs(a), q)); cols = [(lb[i], CI[i], "RdBu_r", lim(CI[i], 99), "2 kb", i) for i in range(6)]
for nm, sh in (("cells", "cells/pool"), ("cells_filtered", "cells, filtered")):
    X, T = PRF[nm], TOT[nm]; al = X.sum(0)
    for i, k in enumerate(ki):
        a = np.log2((E.g(X[k]) + 1) / (E.g((al - X[k]) * T[k] / (T.sum() - T[k])) + 1)); cols.append((f"{TFS[i]} {sh}", a, "RdBu_r", lim(a, 99.5), "2 kb", i))
order = np.concatenate([np.flatnonzero(blk == b)[np.argsort(-CI[b][blk == b][:, CTR].mean(1), kind="stable")] for b in range(6)] + [np.flatnonzero(blk == 6)])
w = lambda nm: f"{nm.replace('_', ', ')}: own-first " + ", ".join(f"{t} {v:.2f}" for t, v in ST[nm]["first"].items()) + f"; p {ST[nm]['p']:.3f}, no CTCF {ST[nm]['p_noCTCF']:.3f}"
ttl = "Round 26A: round 11 ChIP DESeq2 sites, our raw data with each cell counted once per site"
E.heat("cells", f"{ttl}\n{w('cells')}\n{w('cells_filtered')}", blk, cols, order); E.agg("cells", ttl, blk, cols); (O / "r26A_log.txt").write_text("\n".join(E.LOG)); E.say("done")
