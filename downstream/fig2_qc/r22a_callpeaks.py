#!/usr/bin/env python
"""Round 22a (round13/SPEC22.md): re-call the 6 bulk ChIP peak sets with MACS3 so a p and q filter can be applied
(the ENCODE IDR files carry no p-value, column 8 = -1). ChIP reps pooled vs input; keep -log10 p >= 5 and -log10 q >= 2."""
import subprocess

import pandas as pd

from r11_common import SAMPLES
from r13_common import O13, PEAKS, TFS

IN = "/work/users/d/y/dyy12/XuLab/data/chip_inputs/"
INPUT = {"CTCF": [IN + "ENCFF846BEG.bam", IN + "ENCFF064SFP.bam"], **{t: [IN + "ENCFF757KLZ.bam"] for t in ("MAZ", "ZBTB7A", "ZIC2", "ZNF777")}}
OD = O13 / "r22_macs"; OD.mkdir(exist_ok=True)


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def paired(bam):
    return int(sh(f"samtools view {bam} | head -1").split("\t")[1]) & 1


rep = []
for t in TFS:
    tb = [str(b) for (tt, _, b) in SAMPLES if tt == t]; fmt = "BAMPE" if all(paired(b) for b in tb) else "BAM"
    ctl = INPUT.get(t, []); cfmt = ("BAMPE" if ctl and all(paired(b) for b in ctl) else "BAM")
    if ctl and cfmt != fmt:
        fmt = "BAM"  # MACS needs one format for treatment and control
    cmd = f"macs3 callpeak -t {' '.join(tb)} " + (f"-c {' '.join(ctl)} " if ctl else "") + f"-f {fmt} -g hs -q 0.01 -n {t} --outdir {OD}"
    print(cmd, flush=True); sh(cmd + f" 2> {OD}/{t}.macs.log")
    P = pd.read_csv(OD / f"{t}_peaks.narrowPeak", sep="\t", header=None)
    F = P[(P[7] >= 5) & (P[8] >= 2)]; F.to_csv(OD / f"{t}_filtered.narrowPeak", sep="\t", header=False, index=False)
    O = pd.read_csv(PEAKS[t], sep="\t", header=None)
    rep.append(dict(TF=t, format=fmt, control="+".join(c.split("/")[-1] for c in ctl) or "none", reps=len(tb), original_file_peaks=len(O),
                    original_has_p=bool((O[7] >= 0).all()), macs3_q01=len(P), filtered_p1e5_q1e2=len(F)))
R = pd.DataFrame(rep); R.to_csv(O13 / "r22_peak_counts.tsv", sep="\t", index=False); print(R.to_string(index=False), flush=True)
