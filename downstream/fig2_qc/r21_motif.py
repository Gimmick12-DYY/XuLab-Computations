#!/usr/bin/env python
"""Round 21 (round13/SPEC21.md): motif deviation with GC x CpG o/e x ATAC matched background; motif-anchored tornado.
Tables OUT/round13/r21_*, renders fig2_r21_motifdev*, fig2_r21_motif_tornado(_agg)."""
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
    tmp = O13 / "r21_tmp.bed"; pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: [f"s{i}" for i in range(len(c))]}).to_csv(tmp, sep="\t", header=False, index=False)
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
fa = O13 / "r21_atac_peaks.fa"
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

# ================= 1. motif deviation, GC x CpG o/e x ATAC matched =================
def qbin(x, k):
    return np.digitize(x, np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))


NBG = 100


def dev(obs_mat, ix):
    o = obs_mat[:, ix].sum(1); e = np.asarray(obs_mat.sum(1)).ravel() * frac[ix].sum(); return (np.asarray(o).ravel() - e) / np.maximum(e, 1e-9)


RES = {}
for scheme, bins in (("gc_atac", qbin(gc, 10) * 10 + qbin(atac, 10)), ("gc_cpg_atac", qbin(gc, 5) * 25 + qbin(cpg, 5) * 5 + qbin(atac, 5))):
    members = {b: np.flatnonzero(bins == b) for b in np.unique(bins)}; r_ = np.random.default_rng(21)
    BG = {}
    for j, t in enumerate(MOT5):
        ix = np.flatnonzero(ANN[:, j]); BG[t] = np.stack([np.array([r_.choice(members[bins[i]]) for i in ix]) for _ in range(NBG)])
        bgi = BG[t].ravel()
        say(f"[{scheme}] {t} motif peaks n={len(ix)}: GC {gc[ix].mean():.3f} vs bg {gc[bgi].mean():.3f}; CpG o/e {cpg[ix].mean():.3f} vs bg {cpg[bgi].mean():.3f}; "
            f"ATAC {atac[ix].mean():.2f} vs bg {atac[bgi].mean():.2f}")
    Z = np.zeros((len(TF79), len(MOT5)))
    for j, t in enumerate(MOT5):
        ix = np.flatnonzero(ANN[:, j]); d0 = dev(CNT, ix); db = np.stack([dev(CNT, b) for b in BG[t]], 1); Z[:, j] = (d0 - db.mean(1)) / db.std(1)
    ZD = pd.DataFrame(Z, TF79, [f"{t} motif" for t in MOT5]); ZD.to_csv(O13 / f"r21_motifdev_z79_{scheme}.tsv", sep="\t", float_format="%.3f")
    Z6 = ZD.loc[TFS]; M5 = Z6.loc[MOT5].values; M4 = M5[1:, 1:]
    rk = {t: int(1 + (Z[:, j] > ZD.loc[t].values[j]).sum()) for j, t in enumerate(MOT5)}
    top = {f"{t} motif": ", ".join(f"{a} {b:.1f}" for a, b in ZD[f"{t} motif"].sort_values(ascending=False).head(5).items()) for t in MOT5}
    say(f"[{scheme}] pseudobulk z (our TF x motif)\n{Z6.round(2).to_string()}\nown TF rank among 79 {rk}; 5x5 p {perm_p(M5, P5):.4f}; "
        f"4x4 no-CTCF p {perm_p(M4, np.array(list(permutations(range(4))))):.4f}\ntop 5 per motif: " + "\n  ".join(f"{k}: {v}" for k, v in top.items()))
    pcell = []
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
        ok = pi >= 0; X = sp.csr_matrix((np.ones(ok.sum()), (ci[ok], pi[ok])), shape=(len(cl), len(pk_s))); X = X[np.asarray(X.sum(1)).ravel() >= 10]
        for j, u in enumerate(MOT5):
            ix = np.flatnonzero(ANN[:, j]); d0 = dev(X, ix); db = np.stack([dev(X, b) for b in BG[u]], 1)
            zc = (d0 - db.mean(1)) / np.maximum(db.std(1), 1e-9); se = 1.96 * zc.std() / np.sqrt(len(zc))
            pcell.append(dict(TF=t, motif=u, cells=X.shape[0], mean_z=zc.mean(), ci_lo=zc.mean() - se, ci_hi=zc.mean() + se))
    PCZ = pd.DataFrame(pcell); PCZ.to_csv(O13 / f"r21_motifdev_percell_{scheme}.tsv", sep="\t", index=False, float_format="%.4f")
    say(f"[{scheme}] per-cell mean z\n" + PCZ.pivot(index="TF", columns="motif", values="mean_z").loc[TFS].round(3).to_string()
        + "\nown CI: " + "; ".join(f"{r.TF} {r.mean_z:.3f} [{r.ci_lo:.3f}, {r.ci_hi:.3f}]" for r in PCZ.itertuples() if r.TF == r.motif))
    RES[scheme] = (ZD, Z6, rk, PCZ)

ZD, Z6, rk, PCZ = RES["gc_cpg_atac"]
fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]})
v = np.nanmax(np.abs(Z6.values)); ax[0].imshow(Z6.values, cmap="RdBu_r", vmin=-v, vmax=v)
ax[0].set_xticks(range(len(MOT5))); ax[0].set_xticklabels(Z6.columns, rotation=45, fontsize=8); ax[0].set_yticks(range(6)); ax[0].set_yticklabels([f"ours {t}" for t in TFS], fontsize=8)
for i in range(6):
    for j in range(len(MOT5)):
        ax[0].text(j, i, f"{Z6.values[i, j]:.1f}", ha="center", va="center", fontsize=7, fontweight="bold" if TFS[i] == MOT5[j] else "normal")
ax[0].set_title(f"motif deviation z, background matched on GC, CpG o/e, ATAC\nown TF rank among 79: {rk}", fontsize=8)
for j, u in enumerate(MOT5):
    ax[1].scatter(np.full(len(ZD), j) + rng.uniform(-.25, .25, len(ZD)), ZD.iloc[:, j], s=6, color="#999999")
    for t in TFS:
        ax[1].scatter(j, ZD.loc[t].values[j], s=30 if t == u else 14, color="#b2182b" if t == u else "#2166ac", zorder=3)
    for t in ("MBD3", "MTF2"):
        if t in ZD.index:
            ax[1].annotate(t, (j, ZD.loc[t].values[j]), fontsize=5, color="#666666")
ax[1].set_xticks(range(len(MOT5))); ax[1].set_xticklabels([f"{u} motif" for u in MOT5], fontsize=8); ax[1].set_ylabel("deviation z")
ax[1].set_title("all 79 TFs (grey), our 6 (blue), own TF (red); MBD3/MTF2 labelled", fontsize=8)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r21_motifdev_cpg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
fig, ax = plt.subplots(1, len(MOT5), figsize=(15, 3.6))
for j, u in enumerate(MOT5):
    d = PCZ[PCZ.motif == u].set_index("TF").loc[TFS]
    ax[j].errorbar(range(6), d.mean_z, yerr=[d.mean_z - d.ci_lo, d.ci_hi - d.mean_z], fmt="o", color="#444444")
    ax[j].scatter([TFS.index(u)], [d.loc[u, "mean_z"]], color="#b2182b", zorder=3); ax[j].axhline(0, color="k", lw=.5)
    ax[j].set_xticks(range(6)); ax[j].set_xticklabels(TFS, rotation=45, fontsize=7); ax[j].set_title(f"{u} motif, per-cell z (GC/CpG/ATAC matched)", fontsize=7)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r21_motifdev_cpg_percell.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

# ================= 2. motif-anchored tornado =================
say("== motif-anchored tornado")
uniq = ANN.sum(1) == 1; rows = []
for j, t in enumerate(MOT5):
    F = HIT[t]; i = F.sequence_name.astype(int).values; keep = uniq[i]; F = F[keep].head(1000); i = F.sequence_name.astype(int).values
    cen = pk_s[i] - 250 + (F.start.values + F.stop.values) // 2 - 1
    rows.append(pd.DataFrame({"block": j, "chrom": pk_c[i], "summit": cen.astype(np.int64), "score": F.score.values}))
ctl = rng.choice(np.flatnonzero(ANN.sum(1) == 0), 1000, replace=False)
rows.append(pd.DataFrame({"block": len(MOT5), "chrom": pk_c[ctl], "summit": pk_s[ctl], "score": np.nan}))
RW = pd.concat(rows, ignore_index=True); RW.to_csv(O13 / "r21_motif_rows.tsv", sep="\t", index=False)
c, s, blk = RW.chrom.values, RW.summit.values, RW.block.values.astype(int); nb = len(MOT5)
say(f"rows per block {dict(zip(MOT5 + ['ATAC control'], np.bincount(blk)))}")
C = {t: hist(FIVE_DD[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
Num = np.stack([C[t] for t in TFS]); Pool = np.stack([(tot - C[t]) * TOT[t] / (tt - TOT[t]) for t in TFS])
nc, nf, pc, pf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)


def score(sel):
    return np.array([[np.log2((nc[i, x].sum() + .5) / (nf[i, x].sum() + .5)) - np.log2((pc[i, x].sum() + .5) / (pf[i, x].sum() + .5)) for x in sel] for i in range(6)])


idx = [np.flatnonzero(blk == b) for b in range(nb + 1)]
S0 = score(idx); tr = [TFS.index(t) for t in MOT5]; S5 = S0[tr][:, :nb]
first = np.zeros(nb); r_ = np.random.default_rng(2121)
for _ in range(1000):
    S = score([r_.choice(ix, len(ix), replace=True) for ix in idx[:nb]])[tr]; first += np.array([np.argmax(S[k]) == k for k in range(nb)])
T = pd.DataFrame(S0, [f"ours {t}" for t in TFS], [f"{t} motif" for t in MOT5] + ["ATAC control"]); T.to_csv(O13 / "r21_motif_tornado_score.tsv", sep="\t", float_format="%.4f")
say(f"score (ours vs pool, centre-flank)\n{T.round(3).to_string()}\nown block rank {dict(zip(MOT5, [int(1 + (S5[k] > S5[k, k]).sum()) for k in range(nb)]))}; "
    f"own-first {dict(zip(MOT5, np.round(first / 1000, 3)))}; 5x5 p {perm_p(S5, P5):.4f}; no-CTCF p {perm_p(S5[1:, 1:], np.array(list(permutations(range(4))))):.4f}")
# ChIP/input at the rows
IN = "/work/users/d/y/dyy12/XuLab/data/chip_inputs/"
INPUT = {"CTCF": [IN + "ENCFF846BEG.bam", IN + "ENCFF064SFP.bam"], **{t: [IN + "ENCFF757KLZ.bam"] for t in ("MAZ", "ZBTB7A", "ZIC2", "ZNF777")}}


def selflag(bam):
    return "-f 64" if int(sh(f"samtools view {bam} | head -1").split("\t")[1]) & 1 else ""


def depth(bam):
    return int(sh(f"samtools view -c -q 30 -F 0xF04 {selflag(bam)} {bam}").strip())


def ends(bam, bed):
    out = sh(f"samtools view -u -q 30 -F 0xF04 {selflag(bam)} -L {bed} {bam} | bedtools bamtobed -i - | cut -f1,2,3,6")
    D = pd.read_csv(pd.io.common.StringIO(out), sep="\t", header=None, names=["c", "a", "b", "st"])
    p = np.where(D.st == "+", D.a + 100, D.b - 1 - 100)
    return {ch: np.sort(p[(D.c == ch).values]) for ch in D.c.unique()}


bed = O13 / "r21_rows.bed"; pd.DataFrame({0: c, 1: np.maximum(s - 2200, 0), 2: s + 2200}).sort_values([0, 1]).to_csv(bed, sep="\t", header=False, index=False)
g = lambda A: gaussian_filter1d(np.asarray(A, float), 3, axis=-1)
CHIP = np.zeros((6, len(s), 80), np.float32); lab = []
for i, t in enumerate(TFS):
    hc, dc = 0, 0
    for (tt_, _, b_) in SAMPLES:
        if tt_ == t:
            hc = hc + hist(ends(b_, bed), c, s); dc += depth(b_)
    if t in INPUT:
        hi_, di = 0, 0
        for b_ in INPUT[t]:
            hi_ = hi_ + hist(ends(b_, bed), c, s); di += depth(b_)
        CHIP[i] = np.log2((g(hc) + 1) / (g(hi_) * dc / di + 1)); lab.append(f"ChIP/input {t}")
    else:
        CHIP[i] = g(hc) * 1e6 / dc; lab.append(f"ChIP CPM {t}")
OURS = np.log2((g(Num) + 1) / (g(Pool) + 1))
CM = np.array([[np.nanmean(CHIP[i][blk == b][:, CTR]) - np.nanmean(CHIP[i][blk == b][:, FL]) for b in range(nb + 1)] for i in range(6)])
say("bulk ChIP centre - flank at motif blocks\n" + pd.DataFrame(CM, lab, [f"{t} motif" for t in MOT5] + ["ATAC control"]).round(2).to_string())
np.savez_compressed(SD / "tornado21_motif.npz", chrom=c, summit=s, block=blk, chip=CHIP, ours=OURS.astype(np.float32), labels=np.array(lab))
BN = [f"{t} motif (n={len(idx[k])})" for k, t in enumerate(MOT5)] + [f"ATAC control (n={len(idx[nb])})"]
xc = np.linspace(-2, 2, 80)
fig, ax = plt.subplots(1, 12, figsize=(15, 9), sharey=True); bnd = np.r_[0, np.cumsum(np.bincount(blk))]
for j in range(12):
    A = CHIP[j] if j < 6 else OURS[j - 6]; v = np.nanpercentile(np.abs(A), 98) or 1; neg = np.nanmin(A) < 0
    ax[j].imshow(A, aspect="auto", cmap="RdBu_r" if neg else "Reds", vmin=-v if neg else 0, vmax=v, interpolation="nearest")
    for y in bnd[1:-1]:
        ax[j].axhline(y - .5, color="k", lw=.6)
    ax[j].set_title((lab[j].replace(" ", "\n", 1)) if j < 6 else f"log2 ours/pool\n{TFS[j - 6]}", fontsize=7); ax[j].set_xticks([])
ax[0].set_yticks((bnd[:-1] + bnd[1:]) / 2); ax[0].set_yticklabels(BN, fontsize=7)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r21_motif_tornado.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
fig, ax = plt.subplots(nb + 1, 12, figsize=(16, 8), sharex=True)
for b in range(nb + 1):
    for j in range(12):
        A = CHIP[j] if j < 6 else OURS[j - 6]; own = b < nb and TFS[j % 6] == MOT5[b]
        ax[b, j].plot(xc, np.nanmean(A[blk == b], 0), color="#b2182b" if own else "#444444", lw=1.2); ax[b, j].tick_params(labelsize=5)
        if b == 0:
            ax[b, j].set_title(lab[j] if j < 6 else f"ours/pool {TFS[j - 6]}", fontsize=6)
        if j == 0:
            ax[b, j].set_ylabel(BN[b], fontsize=6, rotation=0, ha="right")
for j in range(12):
    lim = [min(a.get_ylim()[0] for a in ax[:, j]), max(a.get_ylim()[1] for a in ax[:, j])]; [a.set_ylim(lim) for a in ax[:, j]]
fig.suptitle("motif-anchored rows (HEK293T ATAC peaks, top 1,000 hits per motif, unique motif); red = own", fontsize=9); fig.tight_layout()
[fig.savefig(FIG / f"fig2_r21_motif_tornado_agg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
(O13 / "r21_log.txt").write_text("\n".join(LOG)); say("done")
