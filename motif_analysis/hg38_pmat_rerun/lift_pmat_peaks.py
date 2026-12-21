"""Lift the per-TF pmat peak BEDs used by the old de novo run (hg19 coordinates)
to hg38 by joining on the pmat peak name against the liftOver output
(pmat_bins_hg38.bed, UCSC hg19ToHg38 chain). Peak order, names and scores are
kept; unmapped peaks are dropped. Writes <out>/<tf>/<tf>.pmat_peaks.bed and
lift_counts.tsv.
"""
import argparse
import os

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--old-root", required=True)
ap.add_argument("--lifted", required=True)
ap.add_argument("--out-root", required=True)
a = ap.parse_args()

lift = pd.read_csv(a.lifted, sep="\t", header=None, names=["c38", "s38", "e38", "name"])
lift = lift.drop_duplicates("name", keep=False).set_index("name")
rows = []
for tf in sorted(os.listdir(a.old_root)):
    bed = os.path.join(a.old_root, tf, f"{tf}.pmat_peaks.bed")
    if not os.path.isfile(bed):
        continue
    b = pd.read_csv(bed, sep="\t", header=None, names=["c", "s", "e", "id", "score", "strand"])
    key = b.c + ":" + b.s.astype(str) + "-" + b.e.astype(str)
    hit = key.isin(lift.index)
    m = b[hit].copy()
    L = lift.loc[key[hit]]
    m["c"], m["s"], m["e"] = L.c38.values, L.s38.values, L.e38.values
    os.makedirs(os.path.join(a.out_root, tf), exist_ok=True)
    m.to_csv(os.path.join(a.out_root, tf, f"{tf}.pmat_peaks.bed"), sep="\t", header=False, index=False)
    rows.append(dict(TF=tf, peaks_hg19=len(b), mapped_hg38=int(hit.sum()), dropped=int((~hit).sum())))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(a.out_root, "lift_counts.tsv"), sep="\t", index=False)
print(out.to_string(index=False))
