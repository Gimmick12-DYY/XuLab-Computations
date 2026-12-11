#!/usr/bin/env python
"""Round 24b (round13/SPEC24.md 4a; one BAM per task): bulk ChIP 5' ends (MAPQ>=30, read 1 if paired) per shared region.
Usage: r24b_count_chip.py <0-11> -> round13/r24/counts/chip_<ChIP>_rep<k>.npy"""
import subprocess
import sys

import numpy as np
import pandas as pd

from r11_common import SAMPLES
from fig2_common import OUT

O24 = OUT / "round13" / "r24"; (O24 / "counts").mkdir(exist_ok=True)
t, rep, bam = SAMPLES[int(sys.argv[1])]
head = subprocess.run(f"samtools view {bam} | head -20000", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout.splitlines()
paired = bool((np.array([int(l.split("\t")[1]) for l in head]) & 1).any())
cmd = f"samtools view -u -q 30 -F 0xF04 {'-f 64' if paired else ''} {bam} | bedtools bamtobed -i - | cut -f1,2,3,6"
pos = {}
p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, text=True, executable="/bin/bash")
for ch in pd.read_csv(p.stdout, sep="\t", header=None, names=["c", "s", "e", "st"], chunksize=5_000_000,
                      dtype={"c": str, "s": np.int64, "e": np.int64, "st": str}):
    five = np.where(ch.st.values == "+", ch.s.values, ch.e.values - 1)
    for c, ix in ch.groupby("c").indices.items():
        pos.setdefault(c, []).append(five[ix])
assert p.wait() == 0
pos = {c: np.sort(np.concatenate(v)) for c, v in pos.items()}
R = pd.read_csv(O24 / "regions.tsv", sep="\t", usecols=["chrom", "start", "end"])
x = np.zeros(len(R), np.int64)
for c, g in R.groupby("chrom"):
    q = pos.get(c)
    if q is not None:
        x[g.index.values] = np.searchsorted(q, g.end.values) - np.searchsorted(q, g.start.values)
np.save(O24 / "counts" / f"chip_{t}_rep{rep}.npy", x)
print(t, rep, "paired" if paired else "single", sum(len(v) for v in pos.values()), int(x.sum()), flush=True)
