#!/usr/bin/env python
"""Round 25c (round13/SPEC25.md): how much imputed and raw signal the round 25 top bins have, ties at the cutoff, and the same for a
version that needs real signal (bin in the top 5% of that TF's own imputed signal). Also R11 enrichment without CTCF is in r25b."""
import numpy as np, pandas as pd, scipy.sparse as sp
from r13_common import imp_setup
from r14_variants import INP, TFS
I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]; M = sp.load_npz(INP / "imp79_mdrop5.npz").tocsr()
bins = np.flatnonzero(fmask); chrom = np.empty(N, object)
for c, (o, n) in off.items(): chrom[o:o + n] = c
bins = bins[np.isin(chrom[bins], [f"chr{i}" for i in range(1, 23)] + ["chrX"])]
C = np.stack([M[I["tf79"].index(t)].toarray().ravel()[bins] for t in TFS]); nc = [I["ncell"][I["tf79"].index(t)] for t in TFS]
raw = np.zeros((6, len(bins)))
for i, t in enumerate(TFS):
    z = np.load(INP / "five" / f"{t}.npz"); a = np.zeros(N)
    for c in z.files:
        if c in off: b = z[c] // 1000; b = b[b < off[c][1]]; a[off[c][0]:off[c][0] + off[c][1]] += np.bincount(b, minlength=off[c][1])
    raw[i] = a[bins]
V = C / np.array(nc)[:, None]; Vn = V / V.mean(1, keepdims=True)
S = np.stack([np.log2((Vn[i] + .05) / (np.delete(Vn, i, 0).mean(0) + .05)) for i in range(6)]); own, best = S.argmax(0), S.max(0); r = np.random.default_rng(2525); out = []
for i, t in enumerate(TFS):
    cut = np.quantile(C[i], .95)
    for nm, ok in (("as run", own == i), ("top 5% own signal", (own == i) & (C[i] >= max(cut, 1)))):
        k = np.flatnonzero(ok & (best > 0)); s = np.sort(best[k])[::-1]; c5 = s[min(499, len(s) - 1)]; q = k[np.lexsort((r.random(len(k)), -best[k]))][:500]
        out.append(dict(TF=t, sites=nm, ncell=int(nc[i]), candidates=len(k), score_at_500=c5, tied_at_cutoff=int((np.abs(best[k] - c5) < 1e-9).sum()), med_cells_own=np.median(C[i, q]),
                        med_cells_others=np.median(np.delete(C, i, 0)[:, q].sum(0)), med_raw_own=np.median(raw[i, q]), med_raw_others=np.median(np.delete(raw, i, 0)[:, q].sum(0)), top5pct_cut_cells=cut))
pd.set_option("display.width", 250); print(pd.DataFrame(out).round(2).to_string(index=False))
