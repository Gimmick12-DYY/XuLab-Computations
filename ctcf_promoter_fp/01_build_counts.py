#!/usr/bin/env python
"""Per-TF 1 kb pseudobulk tracks from the single-cell TF fragment beds (hg38).

For every TF fragment file (TF.<NAME>.bed.gz: chrom start end cell score strand)
each entry is one single-end read (+ strand: full read span; - strand: 1 bp at
the 5' end), so each read is assigned to the 1 kb bin holding its 5' end. Writes, per TF:
  raw    reads per bin
  dedup  reads per bin after collapsing identical (cell, chrom, start, end, strand)
  cells  distinct cells per bin
and for CTCF also the max reads one cell contributes to a bin and the number of
1-bp entries per bin. Output: sparse TF x bin matrices in one .npz + tf_stats.tsv.
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp

ap = argparse.ArgumentParser()
ap.add_argument("--frag-dir", default="/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment")
ap.add_argument("--chrom-sizes", default="/work/users/d/y/dyy12/XuLab/downstream/cache/hg38.chrom.sizes")
ap.add_argument("--out", required=True)
ap.add_argument("--bin", type=int, default=1000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

keep = [f"chr{i}" for i in list(range(1, 23)) + ["X", "Y"]]
cs = pd.read_csv(a.chrom_sizes, sep="\t", header=None, names=["chrom", "size"])
cs = cs[cs.chrom.isin(keep)].set_index("chrom").loc[keep]
nb = (cs["size"].values + a.bin - 1) // a.bin
offs = np.concatenate([[0], np.cumsum(nb)[:-1]])
N = int(nb.sum())
off = dict(zip(keep, offs))
pd.DataFrame({"chrom": keep, "size": cs["size"].values, "nbins": nb, "offset": offs}).to_csv(
    f"{a.out}/bin_index.tsv", sep="\t", index=False)

files = sorted(glob.glob(f"{a.frag_dir}/TF.*.bed.gz"))
tfs = [os.path.basename(f)[3:-7] for f in files]
raw, ded, cel, stats = [], [], [], []
for tf, f in zip(tfs, files):
    d = pd.read_csv(f, sep="\t", header=None, usecols=[0, 1, 2, 3, 5],
                    names=["chrom", "start", "end", "cell", "strand"],
                    dtype={"chrom": "category", "cell": "category", "strand": "category"})
    d = d[d.chrom.isin(keep)]
    five = np.where(d.strand.values == "+", d.start.values, d.end.values - 1)
    g = d.chrom.astype(str).map(off).values + five // a.bin
    d = d.assign(g=g.astype(np.int64))
    r = np.bincount(d.g, minlength=N)
    dd = d.drop_duplicates(["cell", "chrom", "start", "end", "strand"])
    dr = np.bincount(dd.g, minlength=N)
    cg = d[["cell", "g"]].drop_duplicates()
    cr = np.bincount(cg.g, minlength=N)
    raw.append(sp.csr_matrix(r.astype(np.int32)))
    ded.append(sp.csr_matrix(dr.astype(np.int32)))
    cel.append(sp.csr_matrix(cr.astype(np.int32)))
    stats.append(dict(tf=tf, reads=len(d), reads_dedup=len(dd), cells=d.cell.nunique(),
                      frac_1bp=float(((d.end - d.start) <= 1).mean()),
                      median_len_gt1=float((d.end - d.start)[(d.end - d.start) > 1].median())))
    if tf == "CTCF":
        mx = d.groupby(["g", "cell"], observed=True).size().groupby(level=0).max()
        cmax = np.zeros(N, np.int32)
        cmax[mx.index.values] = mx.values
        one = np.bincount(d.g[(d.end - d.start) <= 1], minlength=N)
        np.savez_compressed(f"{a.out}/ctcf_extra.npz",
                            cellmax=sp.csr_matrix(cmax), one_bp=sp.csr_matrix(one.astype(np.int32)))
    print(stats[-1], flush=True)

sp.save_npz(f"{a.out}/raw.npz", sp.vstack(raw).tocsr())
sp.save_npz(f"{a.out}/dedup.npz", sp.vstack(ded).tocsr())
sp.save_npz(f"{a.out}/cells.npz", sp.vstack(cel).tocsr())
pd.DataFrame(stats).to_csv(f"{a.out}/tf_stats.tsv", sep="\t", index=False)
