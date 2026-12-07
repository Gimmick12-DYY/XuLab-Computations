"""Round 13 shared helpers: profiles from bigWigs / 5' end files / imputed matrix, peak/flank and rank tables."""
import subprocess
import sys

import numpy as np
import pandas as pd
import pyBigWig
import scipy.sparse as sp

sys.path.insert(0, "/work/users/d/y/dyy12/XuLab/downstream/fig2_qc")
from fig2_common import BLACKLIST, INP, OUT, REF, ROOT, TFS, bin_index  # noqa: E402,F401

O13 = OUT / "round13"; O13.mkdir(parents=True, exist_ok=True)
SD = ROOT / "paper_figures/fig2/source_data"
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
PEAKS = dict(REF); PEAKS["CTCF"] = ROOT / "downstream/tracks/ctcf_bulk_sources/1_ENCODE_HEK293_ENCFF314ZAL_peaks.bed"
LAB = "/vast/som/xujie_lab/TAGATG-293T/bigwig/macs2/TF.{t}/TF.{t}_peaks.narrowPeak"


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def chip_prof(c, s, W, BW):
    out = np.zeros((6, len(s), 2 * W // BW), np.float32)
    for i, t in enumerate(TFS):
        bw = pyBigWig.open(str(OUT / "round6_diffpeaks/heatmaps/bw" / f"{t}.bw")); L = bw.chroms()
        for r in range(len(s)):
            a, b = int(s[r] - W), int(s[r] + W)
            if a < 0 or b > L.get(c[r], 0):
                continue
            out[i, r] = np.nan_to_num(np.array(bw.stats(c[r], a, b, nBins=2 * W // BW, type="mean"), float))
    return out


def raw_prof(c, s, W, BW):
    edges = np.arange(-W, W + 1, BW); out = np.zeros((6, len(s), len(edges) - 1), np.float32)
    for i, t in enumerate(TFS):
        z = np.load(INP / "five" / f"{t}.npz"); tot = sum(len(z[k]) for k in z.files)
        for ch in np.unique(c):
            if ch not in z.files:
                continue
            q = z[ch]; m = np.flatnonzero(c == ch)
            lo = np.searchsorted(q, s[m] - W); hi = np.searchsorted(q, s[m] + W)
            for r, a, e in zip(m, lo, hi):
                out[i, r] = np.histogram(q[a:e] - s[r], edges)[0]
        out[i] *= 1e6 / tot
    return out


_IMP = {}
def imp_setup():
    if not _IMP:
        bi, off, N = bin_index()
        fr = np.load(INP / "frame.npz", allow_pickle=True)
        mk = np.load(ROOT / "regulatome/m46_stage1_imputed/work/masks_extra.npz")["Mdrop5"]
        reg = pd.read_csv(ROOT / "unified/work/nfya/impute/regions.tsv", header=None)[0].str.extract(r"^(chr[^:]+):(\d+)-")
        kp = reg[0].isin(off).values; idx = np.array([off[x][0] if x in off else 0 for x in reg[0]]) + reg[1].astype(np.int64).values // 1000
        fmask = np.zeros(N, bool); fmask[idx[kp]] = mk[kp]
        _IMP.update(off=off, N=N, tf79=[str(t) for t in fr["tf79"]], ncell=fr["ncells_imp79"], fmask=fmask)
    return _IMP


def imp_prof(c, s, K=10, fn="imp79_mdrop5.npz"):
    I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]
    b0 = np.array([off[x][0] for x in c]) + s // 1000; lo0 = np.array([off[x][0] for x in c]); nb = np.array([off[x][1] for x in c])
    hb = b0[:, None] + np.arange(-K, K + 1)[None, :]; ok = (hb >= lo0[:, None]) & (hb < (lo0 + nb)[:, None]); hb = np.clip(hb, 0, N - 1)
    M = sp.load_npz(INP / fn).tocsr(); out = np.zeros((6, len(s), 2 * K + 1), np.float32)
    for i, t in enumerate(TFS):
        k = I["tf79"].index(t); v = M[k].toarray().ravel() / I["ncell"][k]
        out[i] = np.where(ok & fmask[hb], v[hb], np.nan)
    return out


def peak_flank(P, blk, ctr, fl):
    """P: 6 x rows x bins -> 6 x 6 (track x block) of mean centre / mean flank of the block-mean profile."""
    M = np.zeros((6, 6))
    for i in range(6):
        for b in range(6):
            pr = np.nanmean(P[i, blk == b], 0); M[i, b] = np.nanmean(pr[ctr]) / max(np.nanmean(pr[fl]), 1e-12)
    return M


def ranks(M, by="row"):
    """own-block rank: for track i, rank of block i within row i (1 = highest)."""
    return {t: int(1 + (M[i] > M[i, i]).sum()) for i, t in enumerate(TFS)}


def near_chip(c, a, b, d=250):
    """fraction-ready 6-column boolean: interval [a, b) within d bp of each ChIP's peaks."""
    tmp = O13 / "tmp_near.bed"
    pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: np.arange(len(c))}).to_csv(tmp, sep="\t", header=False, index=False)
    out = np.zeros((len(c), 6), bool)
    for j, t in enumerate(TFS):
        hits = sh(f"bedtools window -u -w {d} -a {tmp} -b {PEAKS[t]}")
        out[[int(l.split("\t")[3]) for l in hits.splitlines()], j] = True
    return out


def table(M, rows, cols):
    return pd.DataFrame(M, [f"{r}" for r in rows], [f"{c}" for c in cols])
