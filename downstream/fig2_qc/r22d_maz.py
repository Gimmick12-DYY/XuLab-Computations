#!/usr/bin/env python
"""Round 22d (round13/SPEC22.md): MAZ motif split into distal (>2 kb from TSS, not CpG-island-like) and promoter (<=2 kb) sites.
Motif deviation (79-TF rank, per-cell CI) and motif-anchored tornado own-first per MAZ site class. Table OUT/round13/r22d_maz_summary.tsv."""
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

from r14_variants import CTR, FL, INP, MOT, O13, SD, TFS, hist  # noqa: E402
from fig2_common import ATAC_BW, MEME_DB, ROOT  # noqa: E402

pd.set_option("display.width", 250)
from r14_variants import tss  # noqa: E402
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


At = pd.read_csv(ATAC, sep="\t", header=None, usecols=[0, 1, 2]); At = At[At[0].isin(CH)].reset_index(drop=True)
Am = ((At[1] + At[2]) // 2).values.astype(np.int64); Ac = At[0].values
from fig2_common import FASTA  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from r11_common import SAMPLES  # noqa: E402


def seqs(c, a, b):  # private tmp file
    tmp = O13 / "r22d_tmp.bed"; pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: [f"s{i}" for i in range(len(c))]}).to_csv(tmp, sep="\t", header=False, index=False)
    out = subprocess.run(f"bedtools getfasta -name -fi {FASTA} -bed {tmp}", shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout.split(">")[1:]
    return [x.split("\n", 1)[1].replace("\n", "").upper() for x in out]


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


FIVE_DD, FR6 = {}, {}
for t in TF79:
    D = frag(t).drop_duplicates(["cell", "c", "p", "st"]); FIVE_DD[t] = {ch: np.sort(g.p.values) for ch, g in D.groupby("c")}
    if t in TFS:
        FR6[t] = D
TOT = {t: sum(len(v) for v in FIVE_DD[t].values()) for t in TF79}

# ---------------- peaks: GC, CpG o/e, ATAC, motif hits ----------------
pk_c, pk_s = Ac, Am; q = seqs(pk_c, pk_s - 250, pk_s + 250)
gc, cpg = np.zeros(len(q)), np.zeros(len(q))
for i, x in enumerate(q):
    n = max(len(x) - x.count("N"), 1); g_, c_ = x.count("G"), x.count("C"); gc[i] = (g_ + c_) / n; cpg[i] = x.count("CG") * n / max(g_ * c_, 1)
bw = pyBigWig.open(str(ATAC_BW))
atac = np.array([np.nan_to_num(bw.stats(ci, int(max(x - 250, 0)), int(x + 250), type="mean")[0] or 0) for ci, x in zip(pk_c, pk_s)])
fa = O13 / "r22d_atac_peaks.fa"
with open(fa, "w") as fh:
    for i, x in enumerate(q):
        fh.write(f">{i}\n{x}\n")
MOT5 = [t for t in TFS if t in MOT]; ANN = np.zeros((len(pk_s), len(MOT5)), bool); HIT = {}
for j, t in enumerate(MOT5):
    F = pd.read_csv(pd.io.common.StringIO(sh(f"fimo --text --thresh 1e-5 --motif {MOT[t]} {MEME_DB} {fa}")), sep="\t")
    F = F.sort_values("score", ascending=False).drop_duplicates("sequence_name"); HIT[t] = F
    ANN[F.sequence_name.astype(int).values, j] = True
say(f"ATAC peaks {len(pk_s)}; motif peaks {dict(zip(MOT5, ANN.sum(0)))}")
CNT = np.zeros((len(TF79), len(pk_s)), np.float32)
for k, t in enumerate(TF79):
    for ch in np.unique(pk_c):
        if ch in FIVE_DD[t]:
            m = np.flatnonzero(pk_c == ch); v = FIVE_DD[t][ch]
            CNT[k, m] = np.searchsorted(v, pk_s[m] + 250) - np.searchsorted(v, pk_s[m] - 250)
frac = CNT.sum(0) / CNT.sum()



def qbin(x, k):
    return np.digitize(x, np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))


def dev(obs_mat, ix):
    o = obs_mat[:, ix].sum(1); e = np.asarray(obs_mat.sum(1)).ravel() * frac[ix].sum(); return (np.asarray(o).ravel() - e) / np.maximum(e, 1e-9)


T_ = pd.read_csv(tss, sep="\t", header=None, usecols=[0, 1, 2]); T_ = T_[T_[0].isin(CH)]
tc, tp = T_[0].values, ((T_[1] + T_[2]) // 2).values.astype(np.int64)
prom = near_mask(pk_c, pk_s, tc, tp, 2000); cgi = (gc > 0.5) & (cpg > 0.6)
jm = MOT5.index("MAZ"); allm = ANN[:, jm]
SUB = {"all": allm, "distal_nonCGI": allm & ~prom & ~cgi, "promoter": allm & prom}
say("MAZ motif peaks " + str({k: int(v.sum()) for k, v in SUB.items()}) + f"; distal but CGI-like (dropped) {int((allm & ~prom & cgi).sum())}")

# per-cell matrices
XC = {}
for t in TFS:
    D = FR6[t]; cl = pd.Index(D.cell.unique()); ci = cl.get_indexer(D.cell); pi = np.full(len(D), -1)
    for ch in np.unique(pk_c):
        m = np.flatnonzero(D.c.values == ch); pm = np.flatnonzero(pk_c == ch)
        if not len(m) or not len(pm):
            continue
        o = np.argsort(pk_s[pm]); ps = pk_s[pm][o]; k = np.searchsorted(ps, D.p.values[m]); best = np.full(len(m), -1)
        for kk in (k - 1, k):
            kk2 = np.clip(kk, 0, len(ps) - 1); ok = np.abs(D.p.values[m] - ps[kk2]) <= 250; best = np.where((best < 0) & ok, pm[o][kk2], best)
        pi[m] = best
    ok = pi >= 0; X = sp.csr_matrix((np.ones(ok.sum()), (ci[ok], pi[ok])), shape=(len(cl), len(pk_s))); XC[t] = X[np.asarray(X.sum(1)).ravel() >= 10]

out = []
for scheme, bins in (("gc_atac", qbin(gc, 10) * 10 + qbin(atac, 10)), ("gc_cpg_atac", qbin(gc, 5) * 25 + qbin(cpg, 5) * 5 + qbin(atac, 5))):
    members = {b: np.flatnonzero(bins == b) for b in np.unique(bins)}
    for name, msk in SUB.items():
        ix = np.flatnonzero(msk); r_ = np.random.default_rng(22)
        # background drawn from the same location class (distal non-CGI / promoter / any), matched on bins
        pool = {"all": np.ones(len(pk_s), bool), "distal_nonCGI": ~prom & ~cgi, "promoter": prom}[name]
        mem = {b: v[pool[v]] for b, v in members.items()}
        BG = np.stack([np.array([r_.choice(mem[bins[i]]) for i in ix]) for _ in range(100)])
        d0 = dev(CNT, ix); db = np.stack([dev(CNT, b) for b in BG], 1); Z = (d0 - db.mean(1)) / db.std(1)
        ZS = pd.Series(Z, TF79).sort_values(ascending=False); rk = int(1 + (Z > ZS["MAZ"]).sum())
        pc = {}
        for t in TFS:
            X = XC[t]; d0 = dev(X, ix); db = np.stack([dev(X, b) for b in BG], 1); zc = (d0 - db.mean(1)) / np.maximum(db.std(1), 1e-9)
            se = 1.96 * zc.std() / np.sqrt(len(zc)); pc[t] = (zc.mean(), zc.mean() - se, zc.mean() + se)
        top6 = max(pc, key=lambda t: pc[t][0])
        say(f"[{scheme} | MAZ motif {name}] n {len(ix)}; GC {gc[ix].mean():.3f} vs bg {gc[BG.ravel()].mean():.3f}; CpG o/e {cpg[ix].mean():.3f} vs {cpg[BG.ravel()].mean():.3f}; "
            f"ATAC {atac[ix].mean():.2f} vs {atac[BG.ravel()].mean():.2f}\n  MAZ pseudobulk z {ZS['MAZ']:.2f}, rank {rk}/79; top 5: " + ", ".join(f"{a} {b:.1f}" for a, b in ZS.head(5).items())
            + "\n  per-cell mean z [95% CI]: " + "; ".join(f"{t} {a:.3f} [{b:.3f}, {c:.3f}]" for t, (a, b, c) in pc.items()) + f"; highest of our 6: {top6}")
        out.append(dict(scheme=scheme, sites=name, n=len(ix), maz_z=ZS["MAZ"], maz_rank79=rk, maz_cell_z=pc["MAZ"][0], maz_cell_lo=pc["MAZ"][1], maz_cell_hi=pc["MAZ"][2],
                        highest_of_6_percell=top6, top5=", ".join(f"{a} {b:.1f}" for a, b in ZS.head(5).items())))

# motif-anchored tornado: replace the MAZ block of the round 21 rows by distal / promoter MAZ sites
uniq = ANN.sum(1) == 1; RW = pd.read_csv(O13 / "r21_motif_rows.tsv", sep="\t"); nb = len(MOT5)
F = HIT["MAZ"]; i_all = F.sequence_name.astype(int).values
for name, msk in SUB.items():
    keep = uniq[i_all] & msk[i_all]; G = F[keep].head(1000); i = G.sequence_name.astype(int).values
    cen = (pk_s[i] - 250 + (G.start.values + G.stop.values) // 2 - 1).astype(np.int64)
    R = pd.concat([RW[RW.block != jm], pd.DataFrame({"block": jm, "chrom": pk_c[i], "summit": cen, "score": G.score.values})], ignore_index=True)
    c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)
    C = {t: hist(FIVE_DD[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
    Num = np.stack([C[t] for t in TFS]); Pool = np.stack([(tot - C[t]) * TOT[t] / (tt - TOT[t]) for t in TFS])
    nc, nf, pc_, pf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)

    def score(sel):
        return np.array([[np.log2((nc[a, x].sum() + .5) / (nf[a, x].sum() + .5)) - np.log2((pc_[a, x].sum() + .5) / (pf[a, x].sum() + .5)) for x in sel] for a in range(6)])
    idx = [np.flatnonzero(blk == b) for b in range(nb + 1)]; tr = [TFS.index(t) for t in MOT5]
    S0 = score(idx); S5 = S0[tr][:, :nb]; first = np.zeros(nb); r_ = np.random.default_rng(2222)
    for _ in range(1000):
        S = score([r_.choice(x, len(x), replace=True) for x in idx[:nb]])[tr]; first += np.array([np.argmax(S[k]) == k for k in range(nb)])
    rk = [int(1 + (S5[k] > S5[k, k]).sum()) for k in range(nb)]
    mz = Num[TFS.index("MAZ")][blk == jm][:, 35:45].sum(1)
    say(f"[tornado, MAZ block = {name}] n MAZ sites {len(idx[jm])}; MAZ reads per site +-250 {mz.mean():.3f}, zero {np.mean(mz == 0):.3f}\n"
        + pd.DataFrame(S0, [f"ours {t}" for t in TFS], [f"{t} motif" for t in MOT5] + ["ATAC control"]).round(3).to_string()
        + f"\n  own rank {dict(zip(MOT5, rk))}; own-first {dict(zip(MOT5, np.round(first / 1000, 3)))}; 5x5 p {perm_p(S5, P5):.4f}; no-CTCF p {perm_p(S5[1:, 1:], np.array(list(permutations(range(4))))):.4f}")
    out.append(dict(scheme="tornado", sites=name, n=len(idx[jm]), maz_own_rank=rk[jm], maz_own_first=first[jm] / 1000, p=perm_p(S5, P5)))
pd.DataFrame(out).to_csv(O13 / "r22d_maz_summary.tsv", sep="\t", index=False, float_format="%.4f")
(O13 / "r22d_log.txt").write_text("\n".join(LOG)); say("done")
