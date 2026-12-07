#!/usr/bin/env python
"""Round 15 (round13/SPEC15.md): bootstrap stability of the 14A distal pool-score diagonal at padj < 0.05 and < 1e-5;
block-mean (ours - pool) profiles with 95% bands. Writes source_data/profiles15_distal{,_q1e5}.npz, OUT/round13/r15_*."""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from r14_variants import CTR, FL, O13, SD, TFS, all_counts, distal_rows, evaluate, sort_own
from r13_common import chip_prof

PERM6 = np.array(list(permutations(range(6)))); PERM5 = np.array(list(permutations(range(5))))
rng = np.random.default_rng(15); NB = 1000


def st(A):
    n = len(A); return np.trace(A) / n - (A.sum() - np.trace(A)) / (n * n - n)


def pval(M, P):
    o = st(M); return o, float(np.mean([st(M[:, p]) >= o - 1e-12 for p in P]))


for cut, tag in ((0.05, ""), (1e-5, "_q1e5")):
    print(f"== padj < {cut}", flush=True); rows = []
    for b, t in enumerate(TFS):
        c, s = distal_rows(t, cut); c, s = c[:1000], s[:1000]; o = sort_own(t, c, s)
        rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
    R = pd.concat(rows, ignore_index=True); c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)
    C, T = all_counts(c, s); sc_ = sum(C.values()); st_ = sum(T.values())
    raw = np.stack([C[t] * 1e6 / T[t] for t in TFS]); pool = np.stack([(sc_ - C[t]) * 1e6 / (st_ - T[t]) for t in TFS])
    rawcnt = np.stack([C[t] for t in TFS]); poolcnt = np.stack([sc_ - C[t] for t in TFS])
    evaluate(f"15{tag or '_q05'}", c, s, blk, raw, rawcnt, pool, poolcnt, TFS)
    cr, fr = raw[:, :, CTR].mean(2), raw[:, :, FL].mean(2); cp, fp = pool[:, :, CTR].mean(2), pool[:, :, FL].mean(2)
    idx = [np.flatnonzero(blk == b) for b in range(6)]

    def score(sel):
        return np.array([[np.log2(max(cr[i, sel[b]].mean(), 1e-9) / max(fr[i, sel[b]].mean(), 1e-9))
                          - np.log2(max(cp[i, sel[b]].mean(), 1e-9) / max(fp[i, sel[b]].mean(), 1e-9)) for b in range(6)] for i in range(6)])
    S0 = score(idx); diff = gaussian_filter1d((raw - pool).astype(float), 2, axis=2)
    prof = np.stack([[diff[i, idx[b]].mean(0) for b in range(6)] for i in range(6)])
    first = np.zeros(6); ps6, ps5, bprof = [], [], []
    for k in range(NB):
        sel = [rng.choice(ix, len(ix), replace=True) for ix in idx]; S = score(sel)
        first += np.array([S[i].argmax() == i for i in range(6)])
        ps6.append(pval(S, PERM6)[1]); ps5.append(pval(S[1:, 1:], PERM5)[1])
        if k < 300:
            bprof.append([[diff[i, sel[b]].mean(0) for b in range(6)] for i in range(6)])
    bprof = np.array(bprof); lo, hi = np.percentile(bprof, [2.5, 97.5], axis=0)
    ps6, ps5 = np.array(ps6), np.array(ps5)
    out = pd.DataFrame({"TF": TFS, "own_first_fraction": first / NB, "n_rows_block": [len(i) for i in idx]})
    out.to_csv(O13 / f"r15{tag}_bootstrap_own_first.tsv", sep="\t", index=False)
    summ = (f"padj<{cut}: point diag-off p = {pval(S0, PERM6)[1]:.4f}, no CTCF {pval(S0[1:, 1:], PERM5)[1]:.3f}\n"
            f"bootstrap p (6 TFs): median {np.median(ps6):.4f}, 95% [{np.percentile(ps6, 2.5):.4f}, {np.percentile(ps6, 97.5):.4f}], frac<0.05 {np.mean(ps6 < .05):.3f}\n"
            f"bootstrap p (no CTCF): median {np.median(ps5):.3f}, 95% [{np.percentile(ps5, 2.5):.3f}, {np.percentile(ps5, 97.5):.3f}], frac<0.05 {np.mean(ps5 < .05):.3f}\n"
            f"own block first, fraction of resamples:\n{out.to_string(index=False)}")
    print(summ, flush=True); (O13 / f"r15{tag}_bootstrap.txt").write_text(summ)
    np.savez_compressed(SD / f"profiles15_distal{tag}.npz", tfs=np.array(TFS), prof=prof, lo=lo, hi=hi, score=S0,
                        own_first=first / NB, n=np.array([len(i) for i in idx]), cut=cut)
print("done")
