#!/usr/bin/env python
"""Round 18 (round13/SPEC18.md): CTCF depth titration on 14A and R17A rows, plus per-TF depth/quality table vs own-first rate."""
from itertools import permutations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from r14_variants import CTR, FL, INP, O13, SD, TFS, all_counts, distal_rows, sort_own
from r13_common import sh

P6 = np.array(list(permutations(range(6)))); NB = 500
DEPTHS = [228_000, 420_000, 600_000, None]; SEEDS = [1, 2, 3]
ATAC = "/vast/som/xujie_lab/Ref/HEK293T/ATAC/HEK293T_ATAC_union3.bed.gz"


def st(A):
    n = len(A); return np.trace(A) / n - (A.sum() - np.trace(A)) / (n * n - n)


def pval(M):
    o = st(M); return float(np.mean([st(M[:, p]) >= o - 1e-12 for p in P6]))


def l2(a, b):
    return np.log2(max(a, 1e-9) / max(b, 1e-9))


# ---------- rows ----------
rows = []
for b, t in enumerate(TFS):
    c, s = distal_rows(t, 0.05); c, s = c[:1000], s[:1000]; o = sort_own(t, c, s)
    rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
R14 = pd.concat(rows, ignore_index=True)
z = np.load(SD / "tornado17_A.npz", allow_pickle=True); m = z["block"] < 6
R17 = pd.DataFrame({"block": z["block"][m], "chrom": z["chrom"][m], "summit": z["summit"][m]})
SETS = {"14A": R14, "17A": R17}


def run(V, Rw):
    c, s, blk = Rw.chrom.values, Rw.summit.values.astype(np.int64), Rw.block.values.astype(int)
    C, T = all_counts(c, s); idx = [np.flatnonzero(blk == b) for b in range(6)]
    out = []
    for dep in DEPTHS:
        for sd in (SEEDS if dep else [0]):
            Cd, Td = dict(C), dict(T)
            if dep:
                p = min(1.0, dep / T["CTCF"]); Cd["CTCF"] = np.random.default_rng(sd).binomial(C["CTCF"].astype(np.int64), p).astype(np.float32)
                Td["CTCF"] = T["CTCF"] * p
            tot = sum(Cd.values()); tt = sum(Td.values())
            N = np.stack([Cd[t] for t in TFS]); Pc = np.stack([tot - Cd[t] for t in TFS]); PT = np.array([tt - Td[t] for t in TFS]); NT = np.array([Td[t] for t in TFS])
            nc, nf = N[:, :, CTR].sum(2), N[:, :, FL].sum(2); pc, pf = Pc[:, :, CTR].sum(2), Pc[:, :, FL].sum(2)
            nwc, nwf = CTR.stop - CTR.start, len(FL)

            def score(sel):
                if V == "14A":  # R15: CPM means, centre/flank of TF minus pool
                    return np.array([[l2(nc[i, sel[b]].mean() / nwc, nf[i, sel[b]].mean() / nwf) - l2(pc[i, sel[b]].mean() / nwc, pf[i, sel[b]].mean() / nwf)
                                      for b in range(6)] for i in range(6)])
                return np.array([[np.log2((nc[i, sel[b]].sum() + .5) / (nf[i, sel[b]].sum() + .5))  # R17: counts + 0.5, pool scaled
                                  - np.log2((pc[i, sel[b]].sum() * NT[i] / PT[i] + .5) / (pf[i, sel[b]].sum() * NT[i] / PT[i] + .5)) for b in range(6)] for i in range(6)])
            S0 = score(idx); rng = np.random.default_rng(100 + sd); first = np.zeros(6); ps = []
            for k in range(NB):
                S = score([rng.choice(ix, len(ix), replace=True) for ix in idx]); first += np.array([S[i].argmax() == i for i in range(6)]); ps.append(pval(S))
            ci = idx[0]
            raw_cf = l2(nc[0, ci].mean() / nwc, nf[0, ci].mean() / nwf)
            out.append(dict(rows=V, ctcf_reads=int(Td["CTCF"]), seed=sd, ctcf_reads_in_ctcf_block_centre=int(nc[0, ci].sum()),
                            ctcf_centre_flank_log2=raw_cf, ctcf_score_minus_pool=S0[0, 0],
                            ctcf_own_rank=int(1 + (S0[0] > S0[0, 0]).sum()), point_p6=pval(S0), boot_p6_median=float(np.median(ps)),
                            **{f"first_{t}": first[i] / NB for i, t in enumerate(TFS)}))
            print(out[-1], flush=True)
    return pd.DataFrame(out)


res = pd.concat([run(V, Rw) for V, Rw in SETS.items()], ignore_index=True)
res.to_csv(O13 / "r18_ctcf_depth.tsv", sep="\t", index=False, float_format="%.4f")
num = [c for c in res.columns if c not in ("rows", "seed")]
summ = res.assign(depth=res.ctcf_reads.round(-4)).groupby(["rows", "depth"])[num].mean()
print(summ.round(3).to_string(), flush=True)

# ---------- per-TF table ----------
cells = pd.read_csv(O13 / "r14C_cells.tsv", sep="\t").set_index("TF")
at = O13 / "r18_atac.bed"; sh(f"zcat {ATAC} | cut -f1-3 | sort -k1,1 -k2,2n | bedtools merge -i - > {at}")
A = pd.read_csv(at, sep="\t", header=None)
r15 = pd.read_csv(O13 / "r15_bootstrap_own_first.tsv", sep="\t").set_index("TF")
full17 = res[(res.rows == "17A") & (res.seed == 0)].iloc[0]; full14 = res[(res.rows == "14A") & (res.seed == 0)].iloc[0]
tab = []
for t in TFS:
    zf = np.load(INP / "five" / f"{t}.npz"); tot = 0; inn = 0
    for ch in zf.files:
        q = zf[ch]; tot += len(q); a = A[A[0] == ch]
        if len(a):
            k = np.searchsorted(a[1].values, q, side="right") - 1; inn += int(((k >= 0) & (q < a[2].values[np.clip(k, 0, None)])).sum())
    tab.append(dict(TF=t, reads_5p=tot, cells=int(cells.loc[t, "cells_total"]), frip_own_macs2=cells.loc[t, "frip_all"], frip_atac=inn / tot,
                    n_14A=int((R14.block == TFS.index(t)).sum()), n_17A=int((R17.block == TFS.index(t)).sum()),
                    own_first_R15=r15.loc[t, "own_first_fraction"], own_first_14A_rerun=full14[f"first_{t}"], own_first_17A=full17[f"first_{t}"]))
Tb = pd.DataFrame(tab); Tb.to_csv(O13 / "r18_tf_table.tsv", sep="\t", index=False, float_format="%.4f")
lines = [Tb.round(3).to_string(index=False)]
for col in ("own_first_R15", "own_first_17A"):
    for x in ("reads_5p", "cells", "frip_atac", "frip_own_macs2"):
        r, p = spearmanr(Tb[x], Tb[col]); lines.append(f"Spearman {col} vs {x}: rho {r:.2f}, p {p:.2f}")
txt = "\n".join(lines); print(txt, flush=True); (O13 / "r18_summary.txt").write_text(summ.round(3).to_string() + "\n\n" + txt)
print("done")
