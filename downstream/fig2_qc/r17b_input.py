#!/usr/bin/env python
"""Round 17 add-on (user approved input download 2026-12-07 16:39Z): log2(ChIP/input) bulk tracks at the round 17 rows.
ChIP = both replicate BAMs pooled (round 11 SAMPLES); input: CTCF -> ENCSR000DTV (ENCFF846BEG + ENCFF064SFP); MAZ,
ZBTB7A, ZIC2, ZNF777 -> HEK293 GFP control ENCFF757KLZ; ZNF282 -> no input, CPM bigWig kept and labelled.
Reads: MAPQ >= 30, flags 0xF04 excluded, R1 only if paired; 5' end shifted 100 bp downstream (fragment centre);
50 bp bins +-2 kb; input scaled to ChIP depth; Gaussian sigma 150 bp; log2((ChIP + 1) / (input + 1)).
Writes source_data/tornado17_{A,B}_input.npz and OUT/round13/r17{A,B}_chip_input_peakflank.tsv."""
import subprocess

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from r11_common import SAMPLES
from r13_common import O13, SD, TFS

IN = "/work/users/d/y/dyy12/XuLab/data/chip_inputs/"
INPUT = {"CTCF": [IN + "ENCFF846BEG.bam", IN + "ENCFF064SFP.bam"], **{t: [IN + "ENCFF757KLZ.bam"] for t in ("MAZ", "ZBTB7A", "ZIC2", "ZNF777")}}
EDG = np.arange(-2000, 2001, 50); CTR, FL = slice(38, 42), np.r_[0:10, 70:80]


def run(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def sel(bam):
    f = int(run(f"samtools view {bam} | head -1").split("\t")[1]); return "-f 64" if f & 1 else ""


def depth(bam):
    return int(run(f"samtools view -c -q 30 -F 0xF04 {sel(bam)} {bam}").strip())


def ends(bam, rows):
    out = run(f"samtools view -u -q 30 -F 0xF04 {sel(bam)} -L {rows} {bam} | bedtools bamtobed -i - | cut -f1,2,3,6")
    D = pd.read_csv(pd.io.common.StringIO(out), sep="\t", header=None, names=["c", "a", "b", "st"])
    p = np.where(D.st == "+", D.a + 100, D.b - 1 - 100)
    return {ch: np.sort(p[(D.c == ch).values]) for ch in D.c.unique()}


def hist(q, c, s):
    out = np.zeros((len(s), len(EDG) - 1), np.float32)
    for ch in np.unique(c):
        if ch in q:
            v = q[ch]; m = np.flatnonzero(c == ch); lo = np.searchsorted(v, s[m] - 2000); hi = np.searchsorted(v, s[m] + 2000)
            for r, a, e in zip(m, lo, hi):
                out[r] = np.histogram(v[a:e] - s[r], EDG)[0]
    return out


def agg(Xr, blk, ng=50):
    rows = []
    for b in range(7):
        ix = np.flatnonzero(blk == b)
        rows += [np.nanmean(Xr[:, p], 1) for p in (np.array_split(ix, min(ng, len(ix))) if len(ix) else []) if len(p)]
    return np.stack(rows, 1)


DEP = {}
for V in "AB":
    z = np.load(SD / f"tornado17_{V}.npz", allow_pickle=True); c, s, blk = z["chrom"].astype(str), z["summit"].astype(np.int64), z["block"]
    rows = O13 / f"r17{V}_rows.bed"
    pd.DataFrame({0: c, 1: np.maximum(s - 2200, 0), 2: s + 2200}).sort_values([0, 1]).to_csv(rows, sep="\t", header=False, index=False)
    out = np.zeros((6, len(s), len(EDG) - 1), np.float32); lab = []
    for i, t in enumerate(TFS):
        if t not in INPUT:
            out[i] = z["chip"][i]; lab.append(f"{t}\nChIP CPM (no input)"); continue
        hc, dc = 0, 0
        for (tt, _, bam) in SAMPLES:
            if tt == t:
                hc = hc + hist(ends(bam, rows), c, s); DEP.setdefault(str(bam), depth(bam)); dc += DEP[str(bam)]
        hi_, di = 0, 0
        for bam in INPUT[t]:
            hi_ = hi_ + hist(ends(bam, rows), c, s); DEP.setdefault(bam, depth(bam)); di += DEP[bam]
        g = lambda A: gaussian_filter1d(np.asarray(A, float), 3, axis=1)
        out[i] = np.log2((g(hc) + 1) / (g(hi_) * dc / di + 1)); lab.append(f"{t}\nlog2 ChIP/input")
        print(f"{V} {t}: ChIP reads {dc:,}, input reads {di:,}", flush=True)
    M = np.array([[np.nanmean(out[i][blk == b][:, CTR]) - np.nanmean(out[i][blk == b][:, FL]) if i != TFS.index("ZNF282") else
                   np.log2(max(np.nanmean(out[i][blk == b][:, CTR]), 1e-9) / max(np.nanmean(out[i][blk == b][:, FL]), 1e-9)) for b in range(7)] for i in range(6)])
    T = pd.DataFrame(M, [f"{t} ChIP" for t in TFS], [f"{t} block" for t in TFS] + ["ATAC control"])
    T.to_csv(O13 / f"r17{V}_chip_input_peakflank.tsv", sep="\t", float_format="%.3f")
    print(f"{V}: ChIP centre - flank of log2 ChIP/input (ZNF282: log2 centre/flank of CPM)\n", T.round(2).to_string(),
          "\nown block rank", {t: int(1 + (M[i, :6] > M[i, i]).sum()) for i, t in enumerate(TFS)}, flush=True)
    np.savez_compressed(SD / f"tornado17_{V}_input.npz", chip_in=out, labels=np.array(lab), agg_chip_in=agg(out, blk))
print("done")
