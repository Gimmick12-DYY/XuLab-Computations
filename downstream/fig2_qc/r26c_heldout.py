#!/usr/bin/env python
"""Round 26C (round13/SPEC26.md, held-out check of 26A): ranks 1,001-2,000 by ChIP LFC, cells counted once."""
import numpy as np
import pandas as pd

from r14_variants import O13, TFS
from r26_common import cf, load, pairs, sites
from r24e_tornado import TF79

A = sites(1000); H = sites(2000); H = H[H.groupby("block").cumcount() >= 1000].reset_index(drop=True); near = np.zeros(len(H), bool)
for c, h in H.groupby("chrom"):
    a = np.sort(A.summit[A.chrom == c].values)
    if len(a):
        i = np.searchsorted(a, h.summit.values); near[h.index] = np.minimum(np.abs(h.summit.values - a[np.clip(i, 0, len(a) - 1)]), np.abs(h.summit.values - a[np.clip(i - 1, 0, len(a) - 1)])) < 2000
H = H[~near].reset_index(drop=True); B = sorted(H.block.unique()); T4 = [TFS[b] for b in B]; lab = H.block.map({b: i for i, b in enumerate(B)}).values; n, nb = len(H), len(B)
print("held-out sites", dict(zip(T4, np.bincount(lab))), "dropped near 26A rows", int(near.sum()))
X = {k: np.zeros((79, 2, n)) for k in ("cells", "reads")}; T = np.zeros(79)
for k, t in enumerate(TF79):
    F, tot = load(t); T[k] = tot.sum(); r, cell, d = pairs(F, H.chrom.values, H.summit.values.astype(np.int64))
    for nm in X:
        X[nm][k] = cf(r, cell, d, n, nm == "cells")
ki = [TF79.index(t) for t in T4]; out = []
for nm, x in X.items():
    Z0 = [x[ki, 0], x[ki, 1]] + [np.stack([(x[:, z].sum(0) - x[k, z]) * T[k] / (T.sum() - T[k]) for k in ki]) for z in (0, 1)]

    def score(l):
        Z = [np.stack([np.bincount(l, a[i], nb) for i in range(nb)]) + .5 for a in Z0]; return np.log2(Z[0] / Z[1]) - np.log2(Z[2] / Z[3])
    enr = lambda S: np.array([S[i, i] - np.delete(S[i], i).mean() for i in range(nb)])
    S = score(lab); o = enr(S); rg = np.random.default_rng(2611); P = np.array([enr(score(rg.permutation(lab))) for _ in range(1000)]); p = lambda a, b: (1 + (a >= b).sum()) / 1001
    print(f"[{nm}] score (rows = our TF, cols = block)\n{pd.DataFrame(S, T4, T4).round(3).to_string()}")
    out += [dict(count=nm, TF=t, own_minus_other=o[i], perm_p=p(P[:, i], o[i]), own_rank=int(1 + (S[i] > S[i, i]).sum())) for i, t in enumerate(T4)]
    out.append(dict(count=nm, TF="mean without CTCF", own_minus_other=o[1:].mean(), perm_p=p(P[:, 1:].mean(1), o[1:].mean())))
D = pd.DataFrame(out); print(D.round(4).to_string(index=False)); D.to_csv(O13 / "r26/r26C_heldout.tsv", sep="\t", index=False, float_format="%.4f")
