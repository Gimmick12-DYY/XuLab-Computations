#!/usr/bin/env python
"""Round 22a (round13/SPEC22.md): filter the bulk ChIP peak files at IDR < 0.01.
ENCODE IDR-thresholded narrowPeak: column 5 = min(int(-125 * log2(IDR)), 1000), so IDR < 0.01 <=> score >= 831.
ZNF282 (our MACS2 call, no IDR) keeps -log10 p >= 5 and -log10 q >= 2 (columns 8, 9).
Writes OUT/round13/r22_idr/{TF}_filtered.narrowPeak and {TF}_peaks.narrowPeak (unfiltered copy)."""
import numpy as np
import pandas as pd

from r13_common import O13, PEAKS, TFS

OD = O13 / "r22_idr"; OD.mkdir(exist_ok=True)
rep = []
for t in TFS:
    P = pd.read_csv(PEAKS[t], sep="\t", header=None)
    if t == "ZNF282":
        keep = (P[7] >= 5) & (P[8] >= 2); rule = "MACS2 -log10p>=5 & -log10q>=2"
    else:
        keep = P[4] >= np.ceil(-125 * np.log2(0.01)); rule = "IDR<0.01 (col5>=831)"
    P.to_csv(OD / f"{t}_peaks.narrowPeak", sep="\t", header=False, index=False)
    P[keep].to_csv(OD / f"{t}_filtered.narrowPeak", sep="\t", header=False, index=False)
    rep.append(dict(TF=t, file=PEAKS[t].name, rule=rule, before=len(P), after=int(keep.sum())))
R = pd.DataFrame(rep); R.to_csv(O13 / "r22_peak_counts.tsv", sep="\t", index=False); print(R.to_string(index=False), flush=True)
