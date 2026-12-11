#!/usr/bin/env python
"""Round 22b (round13/SPEC22.md): R17A unique sites rebuilt from the IDR<0.01 ChIP peaks (main: unique vs the other
5 filtered sets; strict: unique vs the other 5 unfiltered files), tornado + own-first vs the
current R17A; and the round 21 motif-anchored rows restricted to the TF's filtered ChIP peaks."""
import subprocess
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyBigWig  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from r14_variants import BW, CTR, FL, INP, LAB, MOT, O13, SD, TFS, hist, tss  # noqa: E402
from r13_common import PEAKS  # noqa: E402
from r11_common import SAMPLES  # noqa: E402
from fig2_common import FASTA, MEME_DB, ROOT  # noqa: E402

pd.set_option("display.width", 250)
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
OD = O13 / "r22_idr"; FIG = ROOT / "paper_figures/fig2/output"
P6, P5, P4 = (np.array(list(permutations(range(k)))) for k in (6, 5, 4))
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def bed(df, name):
    f = O13 / name; df.to_csv(f, sep="\t", header=False, index=False); return f


def near(c, a, b, other, w):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: np.arange(len(c))}), "r22_near.bed"); out = np.zeros(len(c), bool)
    out[[int(l.split("\t")[3]) for l in sh(f"bedtools window -u -w {w} -a {f} -b {other}").splitlines()]] = True
    return out


def occupancy(c, a, b):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b}), "r22_occ.bed"); occ = np.zeros(len(c), int)
    for t in TF79:
        L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 8]); pk = bed(L[L[8] >= 1.30103][[0, 1, 2]], "r22_pk.bed")
        occ += np.array([int(l.split("\t")[-1]) > 0 for l in sh(f"bedtools intersect -c -a {f} -b {pk}").splitlines()])
    return occ


def seqs(c, a, b):
    tmp = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: [f"s{i}" for i in range(len(c))]}), "r22_seq.bed")
    return [x.split("\n", 1)[1].replace("\n", "").upper() for x in sh(f"bedtools getfasta -name -fi {FASTA} -bed {tmp}").split(">")[1:]]


def motif_centre(t, c, s):
    if t not in MOT:
        return np.zeros(0, int), np.zeros(0, np.int64)
    fa = O13 / f"r22_{t}.fa"
    with open(fa, "w") as fh:
        for i, q in enumerate(seqs(c, s - 100, s + 100)):
            fh.write(f">{i}\n{q}\n")
    F = pd.read_csv(pd.io.common.StringIO(sh(f"fimo --text --thresh 1e-4 --motif {MOT[t]} {MEME_DB} {fa}")), sep="\t")
    F = F.sort_values("p-value").drop_duplicates("sequence_name"); i = F.sequence_name.astype(int).values
    cen = s[i] - 100 + ((F.start.values + F.stop.values) // 2) - 1; o = np.argsort(i); return i[o], cen[o]


def st(M):
    n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)


def perm_p(M, P):
    o = st(M); return float(np.mean([st(M[:, p]) >= o - 1e-12 for p in P]))


# ---------------- peaks ----------------
def load(path, chrom_only=True):
    P = pd.read_csv(path, sep="\t", header=None); P = P[P[0].isin(CH)]
    sm = P[1] + P[9] if P.shape[1] >= 10 else (P[1] + P[2]) // 2
    return pd.DataFrame({"chrom": P[0].values, "start": P[1].values, "end": P[2].values, "summit": sm.values.astype(np.int64), "sig": P[6].values.astype(float)})


FILT = {t: load(OD / f"{t}_filtered.narrowPeak") for t in TFS}
ALLM = {t: load(OD / f"{t}_peaks.narrowPeak") for t in TFS}
ORIG = {t: load(PEAKS[t]) for t in TFS}
say("filtered peaks per ChIP " + str({t: len(FILT[t]) for t in TFS}))
for t in TFS:
    bed(FILT[t][["chrom", "start", "end"]], f"r22_{t}_filt.bed")
FIVE = {t: dict(np.load(INP / "five" / f"{t}.npz")) for t in TF79}
TOT = {t: sum(len(v) for v in FIVE[t].values()) for t in TF79}

z = np.load(SD / "tornado17_A.npz", allow_pickle=True)
R17 = pd.DataFrame({"block": z["block"], "chrom": z["chrom"], "summit": z["summit"].astype(np.int64)})
CTRL = R17[R17.block == 6]
SETS = {"current_R17A": R17}
nrep = []
for V in ("filtered", "strict"):
    rows = []
    for b, t in enumerate(TFS):
        P = FILT[t].sort_values("sig", ascending=False).drop_duplicates(["chrom", "summit"]).reset_index(drop=True)
        oth = [FILT[u][["chrom", "start", "end"]] for u in TFS if u != t]
        if V == "strict":
            oth += [ALLM[u][["chrom", "start", "end"]] for u in TFS if u != t] + [ORIG[u][["chrom", "start", "end"]] for u in TFS if u != t]
        of = bed(pd.concat(oth), "r22_oth.bed")
        uniq = ~near(P.chrom.values, P.start.values, P.end.values, of, 250)
        dist = ~near(P.chrom.values, P.summit.values, P.summit.values + 1, tss, 2000)
        k = np.flatnonzero(uniq & dist); hot = occupancy(P.chrom.values[k], P.summit.values[k] - 250, P.summit.values[k] + 250) >= 40
        k = k[~hot][:1500]; c, s = P.chrom.values[k], P.summit.values[k].copy()
        i, cen = motif_centre(t, c, s); s[i] = cen
        bw = pyBigWig.open(str(BW / f"{t}.bw")); own = np.array([np.nan_to_num(bw.stats(ci, int(x - 250), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
        o = np.argsort(-own, kind="stable"); rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
        nrep.append(dict(variant=V, TF=t, filtered_peaks=len(P), unique=int(uniq.sum()), unique_distal=int((uniq & dist).sum()),
                         nonHOT=int((~hot).sum()), used=len(k), motif_centred=len(i)))
    rows.append(CTRL); SETS[f"{V}_R17A"] = pd.concat(rows, ignore_index=True)
NR = pd.DataFrame(nrep); NR.to_csv(O13 / "r22_n.tsv", sep="\t", index=False); say(NR.to_string(index=False))
say("current R17A n per TF " + str(dict(zip(TFS, np.bincount(R17.block, minlength=7)[:6]))))

# round 21 motif-anchored rows, all vs within the TF's filtered ChIP peaks
MR = pd.read_csv(O13 / "r21_motif_rows.tsv", sep="\t"); MOT5 = [t for t in TFS if t in MOT]
inpk = np.zeros(len(MR), bool)
for j, t in enumerate(MOT5):
    m = np.flatnonzero(MR.block.values == j); F = FILT[t]
    for ch in np.unique(MR.chrom.values[m]):
        mm = m[MR.chrom.values[m] == ch]; G = F[F.chrom == ch].sort_values("start"); a, e = G.start.values, G.end.values
        k = np.searchsorted(a, MR.summit.values[mm], side="right") - 1; inpk[mm] = (k >= 0) & (MR.summit.values[mm] < e[np.clip(k, 0, None)])
MR["in_own_filtered_peak"] = inpk
say("motif rows within own filtered ChIP peak " + str({t: int(inpk[MR.block.values == j].sum()) for j, t in enumerate(MOT5)}))
MRS = MR[(MR.block == len(MOT5)) | MR.in_own_filtered_peak]

# ---------------- scoring ----------------
IN = "/work/users/d/y/dyy12/XuLab/data/chip_inputs/"
INPUT = {"CTCF": [IN + "ENCFF846BEG.bam", IN + "ENCFF064SFP.bam"], **{t: [IN + "ENCFF757KLZ.bam"] for t in ("MAZ", "ZBTB7A", "ZIC2", "ZNF777")}}
DEP = {}


def selflag(b):
    return "-f 64" if int(sh(f"samtools view {b} | head -1").split("\t")[1]) & 1 else ""


def depth(b):
    if b not in DEP:
        DEP[b] = int(sh(f"samtools view -c -q 30 -F 0xF04 {selflag(b)} {b}").strip())
    return DEP[b]


def ends(b, bedf):
    D = pd.read_csv(pd.io.common.StringIO(sh(f"samtools view -u -q 30 -F 0xF04 {selflag(b)} -L {bedf} {b} | bedtools bamtobed -i - | cut -f1,2,3,6")),
                    sep="\t", header=None, names=["c", "a", "b", "st"])
    p = np.where(D.st == "+", D.a + 100, D.b - 1 - 100); return {ch: np.sort(p[(D.c == ch).values]) for ch in D.c.unique()}


g = lambda A: gaussian_filter1d(np.asarray(A, float), 3, axis=-1)


def chip_input(c, s):
    bf = bed(pd.DataFrame({0: c, 1: np.maximum(s - 2200, 0), 2: s + 2200}).sort_values([0, 1]), "r22_rows.bed")
    out = np.zeros((6, len(s), 80), np.float32); lab = []
    for i, t in enumerate(TFS):
        hc, dc = 0, 0
        for (tt, _, b_) in SAMPLES:
            if tt == t:
                hc = hc + hist(ends(str(b_), bf), c, s); dc += depth(str(b_))
        if t in INPUT:
            hi_, di = 0, 0
            for b_ in INPUT[t]:
                hi_ = hi_ + hist(ends(b_, bf), c, s); di += depth(b_)
            out[i] = np.log2((g(hc) + 1) / (g(hi_) * dc / di + 1)); lab.append(f"ChIP/input {t}")
        else:
            out[i] = g(hc) * 1e6 / dc; lab.append(f"ChIP CPM {t}")
    return out, lab


def evaluate(name, R, blocks, own_rows):
    """blocks: names of non-control blocks (block ids 0..k-1), control = last id; own_rows: index into TFS for each block."""
    c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int); k = len(blocks)
    C = {t: hist(FIVE[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
    Num = np.stack([C[t] for t in TFS]); Pool = np.stack([(tot - C[t]) * TOT[t] / (tt - TOT[t]) for t in TFS])
    nc, nf, pc, pf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)
    idx = [np.flatnonzero(blk == b) for b in range(k)]
    R.to_csv(O13 / f"r22_rows_{name}.tsv", sep="\t", index=False)
    W = slice(35, 45)  # +-250 bp in 50 bp bins
    sp_ = []
    for i, t in enumerate(TFS):
        for b in range(k + 1):
            x = Num[i][blk == b][:, W].sum(1)
            sp_.append(dict(rows=name, our_TF=t, block=(blocks + ["ATAC control"])[b], n=len(x), mean=x.mean() if len(x) else np.nan,
                            median=np.median(x) if len(x) else np.nan, zero_frac=(x == 0).mean() if len(x) else np.nan, block_total=int(x.sum())))
    SP = pd.DataFrame(sp_); SP.to_csv(O13 / f"r22_sparsity_{name}.tsv", sep="\t", index=False, float_format="%.3f")
    say(f"[{name}] reads per site within +-250 bp (mean; rows = our TF, cols = block)\n" + SP.pivot(index="our_TF", columns="block", values="mean").loc[TFS, blocks + ["ATAC control"]].round(3).to_string()
        + "\nfraction of sites with 0 reads\n" + SP.pivot(index="our_TF", columns="block", values="zero_frac").loc[TFS, blocks + ["ATAC control"]].round(3).to_string())

    def score(sel):
        return np.array([[np.log2((nc[i, x].sum() + .5) / (nf[i, x].sum() + .5)) - np.log2((pc[i, x].sum() + .5) / (pf[i, x].sum() + .5)) for x in sel] for i in own_rows])
    S0 = score(idx); first = np.zeros(k); r_ = np.random.default_rng(2222)
    for _ in range(1000):
        S = score([r_.choice(ix, len(ix), replace=True) for ix in idx]); first += np.array([np.argmax(S[j]) == j for j in range(k)])
    PP = {6: P6, 5: P5, 4: P4}
    p_all, p_noc = perm_p(S0, PP[k]), perm_p(S0[1:, 1:], PP[k - 1])
    rk = [int(1 + (S0[j] > S0[j, j]).sum()) for j in range(k)]
    say(f"[{name}] n {[len(i) for i in idx]}\n{pd.DataFrame(S0, [TFS[i] for i in own_rows], blocks).round(3).to_string()}\n"
        f"own rank {dict(zip(blocks, rk))}; own-first {dict(zip(blocks, np.round(first / 1000, 3)))}; p {p_all:.4f}, no CTCF {p_noc:.3f}")
    CI, lab = chip_input(c, s)
    CM = np.array([[np.nanmean(CI[i][blk == b][:, CTR]) - np.nanmean(CI[i][blk == b][:, FL]) for b in range(k + 1)] for i in range(6)])
    say(f"[{name}] bulk ChIP centre - flank per block\n" + pd.DataFrame(CM, lab, blocks + ["control"]).round(2).to_string()
        + "\nChIP own block rank " + str({TFS[i]: int(1 + (CM[i, :k] > CM[i, j]).sum()) for j, i in enumerate(own_rows)}))
    OURS = np.log2((g(Num) + 1) / (g(Pool) + 1))
    render(name, CI, lab, OURS, blk, [f"{b} (n={len(i)})" for b, i in zip(blocks, idx)] + [f"ATAC control (n={(blk == k).sum()})"], own_rows)
    return dict(rows=name, **{f"n_{b}": len(i) for b, i in zip(blocks, idx)}, **{f"first_{b}": f for b, f in zip(blocks, first / 1000)},
                **{f"rank_{b}": r for b, r in zip(blocks, rk)}, p=p_all, p_noCTCF=p_noc)


def render(name, CI, lab, OURS, blk, BN, own_rows):
    xc = np.linspace(-2, 2, 80); nb = len(BN)
    fig, ax = plt.subplots(nb, 12, figsize=(16, 1.25 * nb + 1), sharex=True)
    for b in range(nb):
        for j in range(12):
            A = CI[j] if j < 6 else OURS[j - 6]; own = b < nb - 1 and own_rows[b] == j % 6
            if (blk == b).any():
                ax[b, j].plot(xc, np.nanmean(A[blk == b], 0), color="#b2182b" if own else "#444444", lw=1.2)
            ax[b, j].tick_params(labelsize=5)
            if b == 0:
                ax[b, j].set_title(lab[j] if j < 6 else f"ours/pool {TFS[j - 6]}", fontsize=6)
            if j == 0:
                ax[b, j].set_ylabel(BN[b], fontsize=6, rotation=0, ha="right")
    for j in range(12):
        lim = [min(a.get_ylim()[0] for a in ax[:, j]), max(a.get_ylim()[1] for a in ax[:, j])]; [a.set_ylim(lim) for a in ax[:, j]]
    fig.suptitle(f"{name}; red = own block", fontsize=9); fig.tight_layout()
    [fig.savefig(FIG / f"fig2_tornado_r22_{name}_agg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)


res = []
for nm, R in SETS.items():
    res.append(evaluate(nm, R, [f"{t} ChIP-specific" for t in TFS], list(range(6))))
for nm, R in (("motif_all", MR), ("motif_in_own_filtered_peak", MRS)):
    res.append(evaluate(nm, R, [f"{t} motif" for t in MOT5], [TFS.index(t) for t in MOT5]))
pd.DataFrame(res).to_csv(O13 / "r22_summary.tsv", sep="\t", index=False, float_format="%.4f")
(O13 / "r22_log.txt").write_text("\n".join(LOG)); say("done")
