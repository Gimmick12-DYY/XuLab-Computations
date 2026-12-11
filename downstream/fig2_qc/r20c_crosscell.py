#!/usr/bin/env python
"""Round 20 addendum C2 (round13/SPEC20.md): A per-cell classifier, B genome-wide motif-instance deviation (matched background),
C per-cell duplicate removal. Tables OUT/round13/r20_*, renders fig2_r20_{classifier,motifdev,dedup}*."""
import subprocess
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyBigWig  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from r14_variants import CTR, FL, INP, MOT, O13, SD, TFS, distal_rows, hist, seqs, sort_own  # noqa: E402
from fig2_common import ATAC_BW, MEME_DB, ROOT  # noqa: E402

pd.set_option("display.width", 250)
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
FRAG = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.{t}.bed.gz"
ATAC = "/vast/som/xujie_lab/Ref/HEK293T/ATAC/HEK293T_ATAC_union3.bed.gz"
FIG = ROOT / "paper_figures/fig2/output"
P6, P5 = np.array(list(permutations(range(6)))), np.array(list(permutations(range(5))))
rng = np.random.default_rng(20)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def st(M):
    n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)


def perm_p(M, P):
    o = st(M); return float(np.mean([st(M[:, p]) >= o - 1e-12 for p in P]))


def near_mask(c, s, oc, os_, w):
    out = np.zeros(len(s), bool)
    for ch in np.unique(c):
        m = np.flatnonzero(c == ch); q = np.sort(os_[oc == ch])
        if not len(q):
            continue
        k = np.searchsorted(q, s[m]); d = np.minimum(np.abs(s[m] - q[np.clip(k - 1, 0, len(q) - 1)]), np.abs(q[np.clip(k, 0, len(q) - 1)] - s[m]))
        out[m] = d <= w
    return out


def frag(t):
    B = pd.read_csv(FRAG.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "a", "b", "cell", "st"])
    B = B[B.c.isin(CH)]
    return pd.DataFrame({"c": B.c.values, "p": np.where(B.st == "+", B.a, B.b - 1).astype(np.int64), "cell": B.cell.values, "st": B.st.values})


# ---------------- rows ----------------
z = np.load(SD / "tornado17_A.npz", allow_pickle=True)
R17 = pd.DataFrame({"block": z["block"], "chrom": z["chrom"], "summit": z["summit"].astype(np.int64)})
rows = []
for b, t in enumerate(TFS):
    c, s = distal_rows(t, 0.05); c, s = c[:1000], s[:1000]; o = sort_own(t, c, s)
    rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
R14 = pd.concat(rows, ignore_index=True)

At = pd.read_csv(ATAC, sep="\t", header=None, usecols=[0, 1, 2]); At = At[At[0].isin(CH)].reset_index(drop=True)
Am = ((At[1] + At[2]) // 2).values.astype(np.int64); Ac = At[0].values
allsites_c = np.r_[R17.chrom.values, R14.chrom.values]; allsites_s = np.r_[R17.summit.values, R14.summit.values]

# ================= C2: cross-cell duplicates (round13/SPEC20.md addendum) =================
say("== C2 cross-cell duplicates")
F_WC, F_XC, rep = {}, {}, []
for t in TF79:
    B = frag(t); n0 = len(B); D = B.drop_duplicates(["cell", "c", "p", "st"]); X = D.drop_duplicates(["c", "p", "st"])
    F_WC[t] = {ch: np.sort(g.p.values) for ch, g in D.groupby("c")}
    F_XC[t] = {ch: np.sort(g.p.values) for ch, g in X.groupby("c")}
    rep.append(dict(TF=t, reads=n0, within_cell_dedup=len(D), cross_cell_dedup=len(X), within_rate=1 - len(D) / n0,
                    cross_cell_extra_rate=1 - len(X) / len(D)))
XR = pd.DataFrame(rep); XR.to_csv(O13 / "r20c_crosscell_rate.tsv", sep="\t", index=False, float_format="%.4f")
say(XR[XR.TF.isin(TFS)].to_string(index=False)); say(f"all 79: median extra cross-cell rate {XR.cross_cell_extra_rate.median():.4f}, max {XR.cross_cell_extra_rate.max():.4f}")


def own_first(R, FIVE, scoring, NB=1000):
    m = R.block.values < 6; c, s, blk = R.chrom.values[m], R.summit.values[m], R.block.values[m].astype(int)
    C = {t: hist(FIVE[t], c, s) for t in TF79}; T = {t: sum(len(v) for v in FIVE[t].values()) for t in TF79}
    tot, tt = sum(C.values()), sum(T.values()); idx = [np.flatnonzero(blk == b) for b in range(6)]
    N = np.stack([C[t] for t in TFS]); Pc = np.stack([tot - C[t] for t in TFS])
    NT = np.array([T[t] for t in TFS], float); PT = np.array([tt - T[t] for t in TFS], float)
    nc, nf, pc, pf = N[:, :, CTR].sum(2), N[:, :, FL].sum(2), Pc[:, :, CTR].sum(2), Pc[:, :, FL].sum(2)
    nwc, nwf = CTR.stop - CTR.start, len(FL)

    def l2(a, b):
        return np.log2(max(a, 1e-9) / max(b, 1e-9))

    def score(sel):
        if scoring == "R15":
            return np.array([[l2(nc[i, x].mean() / nwc, nf[i, x].mean() / nwf) - l2(pc[i, x].mean() / nwc, pf[i, x].mean() / nwf) for x in sel] for i in range(6)])
        return np.array([[np.log2((nc[i, x].sum() + .5) / (nf[i, x].sum() + .5)) - np.log2((pc[i, x].sum() * NT[i] / PT[i] + .5) / (pf[i, x].sum() * NT[i] / PT[i] + .5))
                          for x in sel] for i in range(6)])
    S0 = score(idx); r = np.random.default_rng(2020); first = np.zeros(6)
    for _ in range(NB):
        S = score([r.choice(ix, len(ix), replace=True) for ix in idx]); first += np.array([np.argmax(S[i]) == i for i in range(6)])
    return first / NB, perm_p(S0, P6), perm_p(S0[1:, 1:], P5), S0


dd = []
for V, R, sc in (("17A", R17, "R17"), ("14A", R14, "R15")):
    f, p6, p5, S0 = own_first(R, F_XC, sc)
    dd.append(dict(rows=V, reads="cross_cell_dedup", **{f"first_{t}": f[i] for i, t in enumerate(TFS)}, p6=p6, p5=p5))
    say(f"[{V} cross-cell dedup] own-first {dict(zip(TFS, np.round(f, 3)))}; p {p6:.4f}, no CTCF {p5:.3f}")
pd.DataFrame(dd).to_csv(O13 / "r20c_crosscell_ownfirst.tsv", sep="\t", index=False, float_format="%.4f")
(O13 / "r20c_log.txt").write_text("\n".join(LOG)); say("done")
