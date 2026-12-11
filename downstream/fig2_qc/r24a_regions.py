#!/usr/bin/env python
"""Round 24a (round13/SPEC24.md 1-3): ChIP union x raw union shared regions -> round13/r24/regions.tsv, r24a_counts.tsv."""
import subprocess
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/downstream/fig2_qc")
from fig2_common import BLACKLIST, OUT, TFS  # noqa: E402
from r13_common import PEAKS  # noqa: E402  (original files, as round 11 regions.bed; CTCF = ENCFF314ZAL)

O13 = OUT / "round13"; O24 = O13 / "r24"; O24.mkdir(exist_ok=True)
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
LAB = "/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"   # read-only
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def load(path, qmin=None):
    P = pd.read_csv(path, sep="\t", header=None); P = P[P[0].isin(CH)]
    if qmin is not None:
        P = P[P[8] >= qmin]
    return pd.DataFrame({"chrom": P[0].values, "start": P[1].values.astype(np.int64), "end": P[2].values.astype(np.int64),
                         "summit": (P[1] + P[9].clip(lower=0)).values.astype(np.int64), "sig": P[6].values.astype(float)})


def merge(df):
    """component id per interval (df sorted by chrom, start)."""
    comp = np.zeros(len(df), np.int64); nid = 0
    for ch, g in df.groupby("chrom", sort=False):
        e = np.maximum.accumulate(g.end.values); new = np.r_[True, g.start.values[1:] >= e[:-1]]
        comp[g.index.values] = nid + np.cumsum(new) - 1; nid += new.sum()
    return comp


SRC = {"chip": {t: load(PEAKS[t]) for t in TFS},
       "raw": {t: load(LAB.format(t=t), 1.30103) for t in TFS}}
rows = []
for src, D in SRC.items():
    for t, P in D.items():
        rows.append(P.assign(src=src, TF=t))
A = pd.concat(rows, ignore_index=True)
A["ci"] = A.chrom.map({c: i for i, c in enumerate(CH)}); A = A.sort_values(["ci", "start", "end"]).reset_index(drop=True)
cnt = []
for src in ("chip", "raw"):
    S = A[A.src == src].reset_index(drop=True); cnt.append(dict(step=f"{src} peaks (6 TFs, before union)", n=len(S)))
    cnt.append(dict(step=f"{src} union (merged)", n=int(merge(S).max() + 1)))
A["comp"] = merge(A)
G = A.groupby("comp").agg(chrom=("chrom", "first"), start=("start", "min"), end=("end", "max"),
                          has_chip=("src", lambda x: (x == "chip").any()), has_raw=("src", lambda x: (x == "raw").any()))
cnt.append(dict(step="all intervals merged", n=len(G)))
cnt.append(dict(step="merged regions with ChIP only", n=int((G.has_chip & ~G.has_raw).sum())))
cnt.append(dict(step="merged regions with raw only", n=int((~G.has_chip & G.has_raw).sum())))
K = G[G.has_chip & G.has_raw].copy(); cnt.append(dict(step="shared (ChIP and raw)", n=len(K)))
f = O24 / "shared_pre.bed"; K.reset_index()[["chrom", "start", "end", "comp"]].to_csv(f, sep="\t", header=False, index=False)
keep = subprocess.run(f"bedtools intersect -v -a {f} -b {BLACKLIST}", shell=True, check=True, capture_output=True, text=True).stdout
kc = set(int(l.split("\t")[3]) for l in keep.splitlines()); K = K[K.index.isin(kc)]
cnt.append(dict(step="shared, blacklist removed", n=len(K)))
for src in ("chip", "raw"):
    for t in TFS:
        m = (A.src == src) & (A.TF == t); Bm = A[m & A.comp.isin(K.index)]
        cnt.append(dict(step=f"{t} {src} peaks in shared regions", n=len(Bm), of=int(m.sum()), frac=round(len(Bm) / max(m.sum(), 1), 3)))
        best = Bm.sort_values("sig", ascending=False).drop_duplicates("comp").set_index("comp")
        K[f"{src}_summit_{t}"] = best.summit.reindex(K.index).values; K[f"{src}_sig_{t}"] = best.sig.reindex(K.index).values
for t in TFS:
    cnt.append(dict(step=f"{t} shared regions with own ChIP peak", n=int(K[f"chip_summit_{t}"].notna().sum())))
    cnt.append(dict(step=f"{t} shared regions with own raw peak", n=int(K[f"raw_summit_{t}"].notna().sum())))
    cnt.append(dict(step=f"{t} shared regions with both own ChIP and own raw peak",
                    n=int((K[f"chip_summit_{t}"].notna() & K[f"raw_summit_{t}"].notna()).sum())))
K = K.reset_index(drop=True); K.insert(3, "id", [f"r{i}" for i in range(len(K))])
w = (K.end - K.start).values
say("shared region width quantiles (bp) " + str(dict(zip(["min", "q05", "q25", "median", "q75", "q95", "max"],
                                                       np.percentile(w, [0, 5, 25, 50, 75, 95, 100]).astype(int)))))
K.drop(columns=["has_chip", "has_raw"]).to_csv(O24 / "regions.tsv", sep="\t", index=False)
K[["chrom", "start", "end", "id"]].to_csv(O24 / "regions.bed", sep="\t", header=False, index=False)
C = pd.DataFrame(cnt); C.to_csv(O24 / "r24a_counts.tsv", sep="\t", index=False); say(C.to_string(index=False))
(O24 / "r24a_log.txt").write_text("\n".join(LOG))
