#!/usr/bin/env python
"""Round 24c (round13/SPEC24.md 4b): our raw fragment 5' ends per shared region in 3 random cell groups per TF (seed 2026).
Usage: r24c_count_raw.py -> counts/raw_<TF>.npy; r24c_count_raw.py merge -> counts_chip.tsv.gz, counts_raw.tsv.gz"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from r11_common import SAMPLES
from fig2_common import OUT, TFS

O24 = OUT / "round13" / "r24"; (O24 / "counts").mkdir(exist_ok=True)
FR = Path("/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment")   # read-only
if len(sys.argv) > 1 and sys.argv[1] == "merge":
    pd.DataFrame({f"{t}_rep{r}": np.load(O24 / "counts" / f"chip_{t}_rep{r}.npy") for t, r, _ in SAMPLES}).to_csv(
        O24 / "counts_chip.tsv.gz", sep="\t", index=False)
    pd.DataFrame({f"{t}_grp{j}": np.load(O24 / "counts" / f"raw_{t}.npy")[:, j] for t in TFS for j in range(3)}).to_csv(
        O24 / "counts_raw.tsv.gz", sep="\t", index=False)
    sys.exit()
R = pd.read_csv(O24 / "regions.tsv", sep="\t", usecols=["chrom", "start", "end"])
info = []
for t in TFS:
    d = pd.read_csv(FR / f"TF.{t}.bed.gz", sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "s", "e", "bc", "st"])
    p = np.where(d.st.values == "+", d.s.values, d.e.values - 1)
    cells = np.sort(d.bc.unique()); rng = np.random.default_rng(2026)
    grp = d.bc.map(dict(zip(cells, rng.integers(0, 3, len(cells))))).values
    C = np.zeros((len(R), 3), np.int64)
    for c, g in R.groupby("chrom"):
        m = d.c.values == c
        if not m.any():
            continue
        q, rr = p[m], grp[m]; o = np.argsort(q); q, rr = q[o], rr[o]
        lo, hi = np.searchsorted(q, g.start.values), np.searchsorted(q, g.end.values)
        for j in range(3):
            cs = np.r_[0, np.cumsum(rr == j)]; C[g.index.values, j] = cs[hi] - cs[lo]
    np.save(O24 / "counts" / f"raw_{t}.npy", C)
    info.append(dict(TF=t, cells=len(cells), reads=len(d),
                     **{f"in_regions_grp{j}": int(C[:, j].sum()) for j in range(3)}))
    print(info[-1], flush=True)
pd.DataFrame(info).to_csv(O24 / "r24c_rawinfo.tsv", sep="\t", index=False)
