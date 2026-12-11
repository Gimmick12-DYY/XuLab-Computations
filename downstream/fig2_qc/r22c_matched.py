#!/usr/bin/env python
"""Round 22c (round13/SPEC22.md): sparsity matching on the R17A-style unique sites, IDR-only (6 TFs) and IDR + q (5 TFs).
Matching: (a) depth thinned to the shallowest TF in the analysis (3 seeds), (b) equal sites per block (3 seeds), (a+b),
(c) rank groups of >= ~20 reads per TF per group (bootstrap over groups)."""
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




# ================= round 22c =================
def build_rows(peaks, tfs, oth_sets):
    rows = []
    for b, t in enumerate(tfs):
        P = peaks[t].sort_values("sig", ascending=False).drop_duplicates(["chrom", "summit"]).reset_index(drop=True)
        of = bed(pd.concat([oth_sets[u][["chrom", "start", "end"]] for u in oth_sets if u != t]), "r22c_oth.bed")
        uniq = ~near(P.chrom.values, P.start.values, P.end.values, of, 250)
        dist = ~near(P.chrom.values, P.summit.values, P.summit.values + 1, tss, 2000)
        k = np.flatnonzero(uniq & dist); hot = occupancy(P.chrom.values[k], P.summit.values[k] - 250, P.summit.values[k] + 250) >= 40
        k = k[~hot][:1500]; c, s = P.chrom.values[k], P.summit.values[k].copy(); i, cen = motif_centre(t, c, s); s[i] = cen
        bw = pyBigWig.open(str(BW / f"{t}.bw")); own = np.array([np.nan_to_num(bw.stats(ci, int(x - 250), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
        o = np.argsort(-own, kind="stable"); rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
        say(f"  both-filter {t}: peaks {len(P)}, unique {int(uniq.sum())}, unique distal {int((uniq & dist).sum())}, used {len(k)}")
    ctl = CTRL.copy(); ctl["block"] = len(tfs); rows.append(ctl)
    return pd.concat(rows, ignore_index=True)


BOTH = {}
for t in TFS:
    P = pd.read_csv(PEAKS[t], sep="\t", header=None)
    keep = ((P[7] >= 5) & (P[8] >= 2)) if t == "ZNF282" else ((P[4] >= 831) & (P[8] >= 2))
    P[keep].to_csv(OD / f"{t}_both.narrowPeak", sep="\t", header=False, index=False); BOTH[t] = load(OD / f"{t}_both.narrowPeak")
say("IDR<0.01 & q<0.01 peaks " + str({t: len(BOTH[t]) for t in TFS}))
TF5 = [t for t in TFS if t != "ZNF777"]
oth5 = {**{t: BOTH[t] for t in TF5}, "ZNF777": FILT["ZNF777"]}
R5 = build_rows(BOTH, TF5, oth5); R5.to_csv(O13 / "r22_rows_both5.tsv", sep="\t", index=False)
R6 = pd.read_csv(O13 / "r22_rows_filtered_R17A.tsv", sep="\t")
W = slice(35, 45)
SEEDS = (1, 2, 3)


def run(name, R, tfs):
    k = len(tfs); ti = [TFS.index(t) for t in tfs]; c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)
    C = {t: hist(FIVE[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
    idx_all = [np.flatnonzero(blk == b) for b in range(k)]; nmin = min(len(i) for i in idx_all); dmin = min(TOT[t] for t in tfs)
    say(f"[{name}] sites per block {dict(zip(tfs, [len(i) for i in idx_all]))}; site-matched n = {nmin}; depth-matched to {dmin:,} reads ({tfs[int(np.argmin([TOT[t] for t in tfs]))]})")

    def mats(seed, thin):
        Num, Pool = [], []
        for t in tfs:
            if thin:
                p_ = min(1.0, dmin / TOT[t]); n_ = np.random.default_rng(seed * 100 + TFS.index(t)).binomial(C[t].astype(np.int64), p_).astype(np.float32); Tt = TOT[t] * p_
            else:
                n_, Tt = C[t], TOT[t]
            Num.append(n_); Pool.append((tot - C[t]) * Tt / (tt - TOT[t]))
        return np.stack(Num), np.stack(Pool)

    def test(Num, Pool, idx, groups=None, seed=0):
        nc, nf, pc, pf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)

        def score(sel):
            return np.array([[np.log2((nc[i, x].sum() + .5) / (nf[i, x].sum() + .5)) - np.log2((pc[i, x].sum() + .5) / (pf[i, x].sum() + .5)) for x in sel] for i in range(k)])
        S0 = score(idx); first = np.zeros(k); r_ = np.random.default_rng(500 + seed)
        for _ in range(1000):
            if groups is None:
                sel = [r_.choice(ix, len(ix), replace=True) for ix in idx]
            else:
                sel = [np.concatenate([gr[j] for j in r_.integers(0, len(gr), len(gr))]) for gr in groups]
            S = score(sel); first += np.array([np.argmax(S[j]) == j for j in range(k)])
        PP = {6: (P6, P5), 5: (P5, P4)}[k]
        return first / 1000, perm_p(S0, PP[0]), perm_p(S0[1:, 1:], PP[1]), S0

    out = []

    def rec(variant, fs, ps, p5s):
        f = np.mean(fs, 0); out.append(dict(analysis=name, variant=variant, **{f"first_{t}": f[j] for j, t in enumerate(tfs)},
                                             p=float(np.mean(ps)), p_noCTCF=float(np.mean(p5s))))
        say(f"[{name} {variant}] own-first {dict(zip(tfs, np.round(f, 3)))}; p {np.mean(ps):.4f}, no CTCF {np.mean(p5s):.3f}" + (" (mean of 3 seeds)" if len(fs) > 1 else ""))

    Nu, Pu = mats(0, False); f, p, p5, _ = test(Nu, Pu, idx_all); rec("unmatched", [f], [p], [p5])
    for var in ("depth", "sites", "depth+sites"):
        fs, ps, p5s = [], [], []
        for sd in SEEDS:
            Num, Pool = mats(sd, "depth" in var)
            idx = [np.sort(np.random.default_rng(sd + 10 * b).choice(ix, nmin, replace=False)) for b, ix in enumerate(idx_all)] if "sites" in var else idx_all
            f, p, p5, _ = test(Num, Pool, idx, seed=sd); fs.append(f); ps.append(p); p5s.append(p5)
        rec(var, fs, ps, p5s)
    # rank groups (rows in each block are ordered by own ChIP signal)
    for var, (Num, Pool) in (("groups", (Nu, Pu)), ("groups+depth", mats(1, True))):
        groups, gs = [], {}
        for b, ix in enumerate(idx_all):
            per_site = Num[:, ix][:, :, W].sum(2).mean()  # mean reads per site per TF within +-250 bp
            gsz = int(max(1, np.ceil(20 / max(per_site, 1e-9)))); gs[tfs[b]] = gsz
            groups.append([ix[i:i + gsz] for i in range(0, len(ix), gsz)])
        say(f"[{name} {var}] group size (sites) per block {gs}; groups per block {dict(zip(tfs, [len(g_) for g_ in groups]))}")
        f, p, p5, _ = test(Num, Pool, idx_all, groups=groups); rec(var, [f], [p], [p5])
    # sparsity table (unmatched and depth-matched seed 1)
    sp_ = []
    for var, (Num, _) in (("unmatched", (Nu, Pu)), ("depth", mats(1, True))):
        for i, t in enumerate(tfs):
            for b in range(k + 1):
                x = Num[i][blk == b][:, W].sum(1)
                sp_.append(dict(analysis=name, reads=var, our_TF=t, block=(tfs + ["ATAC control"])[b], mean=x.mean(), median=np.median(x), zero_frac=(x == 0).mean(), total=int(x.sum())))
    SP = pd.DataFrame(sp_); SP.to_csv(O13 / f"r22c_sparsity_{name}.tsv", sep="\t", index=False, float_format="%.3f")
    for var in ("unmatched", "depth"):
        say(f"[{name}] reads per site +-250 bp, {var} (rows = our TF, cols = block)\n" + SP[SP.reads == var].pivot(index="our_TF", columns="block", values="mean").loc[tfs, tfs + ["ATAC control"]].round(3).to_string())
    # render: depth + sites matched (seed 1) next to ChIP/input
    Num, Pool = mats(1, True); keep = np.concatenate([np.sort(np.random.default_rng(1 + 10 * b).choice(ix, nmin, replace=False)) for b, ix in enumerate(idx_all)] + [np.flatnonzero(blk == k)])
    keep = np.sort(keep); CI, lab = chip_input(c[keep], s[keep])
    full = np.zeros((6, len(keep), 80), np.float32)
    for j, i in enumerate(ti):
        full[i] = np.log2((g(Num[j][keep]) + 1) / (g(Pool[j][keep]) + 1))
    BN = [f"{t} ChIP-specific (n={nmin})" for t in tfs] + [f"ATAC control (n={(blk == k).sum()})"]
    render(f"matched_{name}", CI, lab, full, blk[keep], BN, ti)
    return out


res = run("idr6", R6, TFS) + run("both5", R5, TF5)
pd.DataFrame(res).to_csv(O13 / "r22c_summary.tsv", sep="\t", index=False, float_format="%.4f")
(O13 / "r22c_log.txt").write_text("\n".join(LOG)); say("done")
