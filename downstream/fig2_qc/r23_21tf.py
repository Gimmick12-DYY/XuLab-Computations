#!/usr/bin/env python
"""Round 23 (round13/SPEC23.md): 21-TF specificity test from the HEK293/HEK293T peak sets in data/benchmark_alternatives
(read only) plus the 6 Fig 2 references. Unique sites per TF, our reads pool-subtracted and depth-matched, own-first,
diagonal p (all / no CTCF / sharp only), aggregated renders, motif deviation for the TFs with a HOCOMOCO motif."""
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from r14_variants import CTR, FL, INP, LAB, O13, SD, hist, tss  # noqa: E402
from fig2_common import ATAC_BW, FASTA, MEME_DB, ROOT  # noqa: E402
import pyBigWig  # noqa: E402

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
BA = Path("/work/users/d/y/dyy12/XuLab/data/benchmark_alternatives")
OD = O13 / "r23_peaks"; OD.mkdir(exist_ok=True)
FIG = ROOT / "paper_figures/fig2/output"
CHAIN = "/work/users/d/y/dyy12/XuLab/downstream/cache/hg19ToHg38.over.chain.gz"
LOG = []
DOMAIN = {"EZH2", "SETDB1", "HP1", "PCGF6"}
MOTIF = {"CTCF": "CTCF_HUMAN.H11MO.0.A", "FOXK1": "FOXK1_HUMAN.H11MO.0.A", "MAZ": "MAZ_HUMAN.H11MO.0.A", "MLX": "MLX_HUMAN.H11MO.0.D",
         "RBPJ": "SUH_HUMAN.H11MO.0.A", "RELA": "TF65_HUMAN.H11MO.0.A", "ZBTB7A": "ZBT7A_HUMAN.H11MO.0.A", "ZIC2": "ZIC2_HUMAN.H11MO.0.D",
         "ZNF143": "ZN143_HUMAN.H11MO.0.A", "ZNF282": "ZN282_HUMAN.H11MO.0.D", "ZNF768": "ZN768_HUMAN.H11MO.0.C"}


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def bed(df, name):
    f = O13 / name; df.to_csv(f, sep="\t", header=False, index=False); return f


# ---------------- 1. one peak set per TF ----------------
R22 = O13 / "r22_idr"
CA = lambda t, s: BA / "chipatlas" / t / f"{s}.05.bed"  # noqa: E731
# (TF, label, cell line, path, kind); kind: idr = ENCODE IDR file (keep col5 >= 831), ca = ChIP-Atlas q<1e-5 (all kept),
# r22 = already-filtered Fig 2 reference, imb = Imbeault 2017 MACS1.4 hg19 (score = -10log10 p; keep >= 50, lift to hg38)
CAND = [("CTCF", "ENCODE ENCFF314ZAL (Fig 2 ref, IDR<0.01)", "HEK293", R22 / "CTCF_filtered.narrowPeak", "r22"),
        ("MAZ", "ENCODE (Fig 2 ref, IDR<0.01)", "HEK293", R22 / "MAZ_filtered.narrowPeak", "r22"),
        ("ZBTB7A", "ENCODE (Fig 2 ref, IDR<0.01)", "HEK293", R22 / "ZBTB7A_filtered.narrowPeak", "r22"),
        ("ZIC2", "ENCODE (Fig 2 ref, IDR<0.01)", "HEK293", R22 / "ZIC2_filtered.narrowPeak", "r22"),
        ("ZNF777", "ENCODE (Fig 2 ref, IDR<0.01)", "HEK293", R22 / "ZNF777_filtered.narrowPeak", "r22"),
        ("ZNF282", "GSM2466515 own MACS2 (p<1e-5, q<0.01)", "HEK293T", R22 / "ZNF282_filtered.narrowPeak", "r22")]
for f in sorted((BA / "encode" / "ZNF768").glob("*.bed.gz")):
    CAND.append(("ZNF768", f"ENCODE {f.name.split('.')[0]}", "HEK293", f, "idr"))
for f in sorted((BA / "encode" / "SETDB1").glob("*.bed.gz")):
    CAND.append(("SETDB1", f"ENCODE {f.name.split('.')[0]}", "HEK293", f, "idr"))
for t, srx, cell, note in [("SETDB1", "SRX10977220", "HEK293", ""), ("SETDB1", "SRX10977221", "HEK293", ""),
                           ("EZH2", "SRX339949", "HEK293", ""), ("EZH2", "SRX396276", "HEK293", "N-term pull-down"),
                           ("EZH2", "SRX396278", "HEK293", "C-term pull-down"), ("EZH2", "SRX4599909", "HEK293", "K27WT 0 h"),
                           ("FOXK1", "SRX367492", "HEK293", ""), ("GLYR1", "SRX13134696", "HEK293", ""), ("GLYR1", "SRX13134697", "HEK293", ""),
                           ("HP1", "SRX170376", "HEK293", "HP1a CBX5"), ("HP1", "SRX170377", "HEK293", "HP1b CBX1"),
                           ("MBD3", "SRX19843161", "HEK293", "WT"), ("MBD3", "SRX3114572", "HEK293T", "GSE102945; GEO says HEK293T"),
                           ("MLX", "SRX20729530", "HEK293", "WT rep1"), ("MLX", "SRX20729531", "HEK293", "WT rep2"),
                           ("PCGF6", "SRX113585", "HEK293", "FH-PCGF6"), ("RBPJ", "SRX15903465", "HEK293", "CUT&Tag"),
                           ("RBPJ", "SRX15903462", "HEK293", "CUT&Tag, FBXO42 WT"),
                           ("RELA", "SRX2255898", "HEK293", "p65 control"), ("RELA", "SRX4894935", "HEK293", "p65 TNF 0 h"),
                           ("WIZ", "SRX738356", "HEK293", ""), ("ZNF644", "SRX738355", "HEK293", ""),
                           ("ZNF143", "SRX159130", "HEK293T", "293T-REx"), ("ZNF143", "SRX25254556", "HEK293T", "untreated rep1"),
                           ("ZNF143", "SRX25254547", "HEK293T", "untreated rep2"), ("ZNF143", "SRX25254548", "HEK293T", "untreated rep3"),
                           ("ZNF143", "SRX25254549", "HEK293T", "untreated rep4")]:
    CAND.append((t, f"ChIP-Atlas {srx} {note}".strip(), cell, CA(t, srx), "ca"))
CAND.append(("ZNF79", "GEO GSM2466669 Imbeault 2017 ChIP-exo (MACS1.4, lifted hg19->hg38)", "HEK293T",
             BA / "geo/ZNF79/GSM2466669_ZNF79_peaks_processed_score_signal_exo.bed.gz", "imb"))
TF21 = sorted({c[0] for c in CAND}, key=lambda t: (t != "CTCF", t))


def read_set(path, kind):
    P = pd.read_csv(path, sep="\t", header=None, comment="t", compression="infer")  # 'track' header lines skipped
    if kind == "imb":
        P = P[P[4] >= 50]; f = OD / "znf79_hg19.bed"; P[[0, 1, 2, 4]].to_csv(f, sep="\t", header=False, index=False)
        sh(f"liftOver {f} {CHAIN} {OD}/znf79_hg38.bed {OD}/znf79_unmapped.bed")
        L = pd.read_csv(OD / "znf79_hg38.bed", sep="\t", header=None)
        return pd.DataFrame({"chrom": L[0], "start": L[1], "end": L[2], "summit": (L[1] + L[2]) // 2, "sig": L[3].astype(float)}), len(P)
    if kind == "idr":
        P = P[P[4] >= 831]
    n = len(P)
    sm = P[1] + P[9] if (P.shape[1] >= 10 and (P[9] >= 0).all()) else (P[1] + P[2]) // 2
    return pd.DataFrame({"chrom": P[0].values, "start": P[1].values, "end": P[2].values, "summit": sm.values.astype(np.int64), "sig": P[6].values.astype(float)}), n


inv, SETS = [], {}
for t, label, cell, path, kind in CAND:
    try:
        ok = sh(f"gzip -t {path} && echo ok") if str(path).endswith(".gz") else "ok"
        D, n = read_set(path, kind); D = D[D.chrom.isin(CH)].reset_index(drop=True)
        inv.append(dict(TF=t, source=label, cell=cell, path=str(path), rule={"idr": "IDR<0.01", "ca": "ChIP-Atlas MACS2 q<1e-5 (bed05)", "r22": "round 22 filter",
                        "imb": "MACS1.4 p<1e-5, lifted"}[kind], peaks_passing=len(D), median_width=int((D.end - D.start).median()) if len(D) else 0, intact=ok.strip() == "ok"))
        SETS[(t, label)] = D
    except Exception as e:
        inv.append(dict(TF=t, source=label, cell=cell, path=str(path), rule=kind, peaks_passing=0, median_width=0, intact=False, error=str(e)[:80]))
INV = pd.DataFrame(inv)
# choice: HEK293T if available, then most peaks passing
INV["chosen"] = False
for t in TF21:
    S = INV[(INV.TF == t) & (INV.peaks_passing > 0)]
    S = S[S.cell == "HEK293T"] if (S.cell == "HEK293T").any() and t not in ("CTCF", "MAZ", "ZBTB7A", "ZIC2", "ZNF777") else S
    if len(S):
        INV.loc[S.peaks_passing.idxmax(), "chosen"] = True
TF21 = [t for t in TF21 if INV[(INV.TF == t) & INV.chosen].shape[0]]
INV.to_csv(O13 / "r23_inventory.tsv", sep="\t", index=False); say(INV.drop(columns=["path"]).to_string(index=False))
CH_ = INV[INV.chosen].set_index("TF").loc[TF21]
PK = {t: SETS[(t, CH_.loc[t, "source"])] for t in TF21}
for t in TF21:
    PK[t].to_csv(OD / f"{t}_chosen.bed", sep="\t", header=False, index=False)
DOM = set(DOMAIN) | {t for t in TF21 if CH_.loc[t, "median_width"] > 2000}
SHARP = [t for t in TF21 if t not in DOM]
say(f"domain marks {sorted(DOM)}; sharp {SHARP}")

# ---------------- 2. unique sites ----------------
def near(c, a, b, other, w):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: np.arange(len(c))}), "r23_near.bed"); out = np.zeros(len(c), bool)
    out[[int(l.split("\t")[3]) for l in sh(f"bedtools window -u -w {w} -a {f} -b {other}").splitlines()]] = True
    return out


def occupancy(c, a, b):
    f = bed(pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b}), "r23_occ.bed"); occ = np.zeros(len(c), int)
    for t in TF79:
        L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 8]); pk = bed(L[L[8] >= 1.30103][[0, 1, 2]], "r23_pk.bed")
        occ += np.array([int(l.split("\t")[-1]) > 0 for l in sh(f"bedtools intersect -c -a {f} -b {pk}").splitlines()])
    return occ


rows, nrep = [], []
REUSE = (O13 / "r23_rows.tsv").exists() and (O13 / "r23_n.tsv").exists()
for b, t in enumerate([] if REUSE else TF21):
    P = PK[t].sort_values("sig", ascending=False).drop_duplicates(["chrom", "summit"]).reset_index(drop=True)
    of = bed(pd.concat([PK[u][["chrom", "start", "end"]] for u in TF21 if u != t]), "r23_oth.bed")
    uniq = ~near(P.chrom.values, P.start.values, P.end.values, of, 250)
    dist = ~near(P.chrom.values, P.summit.values, P.summit.values + 1, tss, 2000)
    k = np.flatnonzero(uniq & dist)
    hot = occupancy(P.chrom.values[k], P.summit.values[k] - 250, P.summit.values[k] + 250) >= 40 if len(k) else np.zeros(0, bool)
    k = k[~hot][:1500]
    rows.append(pd.DataFrame({"block": b, "chrom": P.chrom.values[k], "summit": P.summit.values[k]}))
    nrep.append(dict(TF=t, cell=CH_.loc[t, "cell"], source=CH_.loc[t, "source"], peaks=len(P), unique=int(uniq.sum()), unique_distal=int((uniq & dist).sum()),
                     nonHOT=int((~hot).sum()), used=len(k), domain=t in DOM))
z = np.load(SD / "tornado17_A.npz", allow_pickle=True)
ctl = pd.DataFrame({"block": len(TF21), "chrom": z["chrom"][z["block"] == 6], "summit": z["summit"][z["block"] == 6].astype(np.int64)})
if REUSE:
    R = pd.read_csv(O13 / "r23_rows.tsv", sep="\t"); NR = pd.read_csv(O13 / "r23_n.tsv", sep="\t"); say("reusing r23_rows.tsv from the first run")
else:
    R = pd.concat(rows + [ctl], ignore_index=True); R.to_csv(O13 / "r23_rows.tsv", sep="\t", index=False)
    NR = pd.DataFrame(nrep); NR.to_csv(O13 / "r23_n.tsv", sep="\t", index=False)
say(NR.to_string(index=False))

# ---------------- 3. scoring ----------------
FIVE = {t: dict(np.load(INP / "five" / f"{t}.npz")) for t in TF79}
TOT = {t: sum(len(v) for v in FIVE[t].values()) for t in TF79}
c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int); K = len(TF21)
C = {t: hist(FIVE[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
say("reads per TF " + str({t: TOT[t] for t in TF21}))
dmin = min(TOT[t] for t in SHARP); say(f"depth-matched to {dmin:,} reads ({min(SHARP, key=lambda t: TOT[t])}, shallowest sharp TF; domain marks thinned to the same or kept if shallower)")
idx = [np.flatnonzero(blk == b) for b in range(K + 1)]
ok_blocks = [b for b in range(K) if len(idx[b]) >= 20]
say("blocks with < 20 sites (left out of p and own-first): " + str([TF21[b] for b in range(K) if b not in ok_blocks]))


def mats(seed):
    Num, Pool = [], []
    for t in TF21:
        if seed is None:
            n_, Tt = C[t], TOT[t]
        else:
            p_ = min(1.0, dmin / TOT[t]); n_ = np.random.default_rng(seed * 100 + TF79.index(t)).binomial(C[t].astype(np.int64), p_).astype(np.float32); Tt = TOT[t] * p_
        Num.append(n_); Pool.append((tot - C[t]) * Tt / (tt - TOT[t]))
    return np.stack(Num), np.stack(Pool)


def st(M):
    n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)


def perm_p(M, nperm=20000, seed=0):
    r_ = np.random.default_rng(seed); o = st(M); n = len(M)
    return float((1 + sum(st(M[:, r_.permutation(n)]) >= o - 1e-12 for _ in range(nperm))) / (nperm + 1))


def run(Num, Pool, seed):
    nc, nf, pc, pf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)

    def score(sel):
        A = np.stack([nc[:, x].sum(1) for x in sel], 1); B = np.stack([nf[:, x].sum(1) for x in sel], 1)
        Cc = np.stack([pc[:, x].sum(1) for x in sel], 1); D = np.stack([pf[:, x].sum(1) for x in sel], 1)
        return np.log2((A + .5) / (B + .5)) - np.log2((Cc + .5) / (D + .5))
    S0 = score(idx); first = np.zeros(K); r_ = np.random.default_rng(2323 + seed)
    for _ in range(1000):
        S = score([r_.choice(ix, len(ix), replace=True) if len(ix) else ix for ix in idx[:K]]); Sb = S[np.ix_(ok_blocks, ok_blocks)]
        first[ok_blocks] += (np.argmax(Sb, 1) == np.arange(len(ok_blocks)))
    return S0, first / 1000


res = {}
for nm, seeds in (("unmatched", [None]), ("depth", [1, 2, 3])):
    Ss, Fs = [], []
    for sd in seeds:
        Num, Pool = mats(sd); S0, f = run(Num, Pool, 0 if sd is None else sd); Ss.append(S0); Fs.append(f)
    S0, f = np.mean(Ss, 0), np.mean(Fs, 0); res[nm] = (S0, f)
    SD_ = pd.DataFrame(S0, [f"ours {t}" for t in TF21], [f"{t} sites" for t in TF21] + ["ATAC control"]); SD_.to_csv(O13 / f"r23_scores_{nm}.tsv", sep="\t", float_format="%.4f")
    ob = [TF21[b] for b in ok_blocks]; M = S0[np.ix_(ok_blocks, ok_blocks)]
    nc_ = [i for i, t in enumerate(ob) if t != "CTCF"]; sh_ = [i for i, t in enumerate(ob) if t in SHARP]; shn = [i for i in sh_ if ob[i] != "CTCF"]
    p_all, p_noc, p_sh, p_shn = perm_p(M), perm_p(M[np.ix_(nc_, nc_)]), perm_p(M[np.ix_(sh_, sh_)]), perm_p(M[np.ix_(shn, shn)])
    rk = {TF21[b]: int(1 + (S0[b, :K] > S0[b, b]).sum()) for b in ok_blocks}
    col = {TF21[b]: int(1 + (S0[:, b] > S0[b, b]).sum()) for b in ok_blocks}
    T = pd.DataFrame({"TF": TF21, "cell": [CH_.loc[t, "cell"] for t in TF21], "n_sites": [len(idx[b]) for b in range(K)], "domain": [t in DOM for t in TF21],
                      "own_score": [S0[b, b] for b in range(K)], "own_rank_across_blocks": [rk.get(t) for t in TF21],
                      "own_rank_among_21_at_own_block": [col.get(t) for t in TF21], "own_first": f, "reads": [TOT[t] for t in TF21]})
    T.to_csv(O13 / f"r23_per_tf_{nm}.tsv", sep="\t", index=False, float_format="%.4f")
    say(f"== {nm}\n{T.round(3).to_string(index=False)}\ndiagonal p: all {p_all:.4f}; no CTCF {p_noc:.4f}; sharp only {p_sh:.4f}; sharp no CTCF {p_shn:.4f}")
    res[nm] = (S0, f, dict(p_all=p_all, p_noCTCF=p_noc, p_sharp=p_sh, p_sharp_noCTCF=p_shn))
pd.DataFrame({k: v[2] for k, v in res.items()}).T.to_csv(O13 / "r23_pvalues.tsv", sep="\t", float_format="%.4f")

# ChIP presence: fraction of rows of each block within +-250 bp of each chosen set
PRES = np.zeros((K + 1, K))
for j, u in enumerate(TF21):
    pf_ = bed(PK[u][["chrom", "start", "end"]], "r23_pres.bed"); hit = near(c, s - 1, s + 1, pf_, 250)
    PRES[:, j] = [hit[blk == b].mean() for b in range(K + 1)]
pd.DataFrame(PRES, [f"{t} sites" for t in TF21] + ["ATAC control"], [f"ChIP {t}" for t in TF21]).to_csv(O13 / "r23_chip_presence.tsv", sep="\t", float_format="%.3f")

# ---------------- 4. renders ----------------
S0 = res["depth"][0]; lab = [f"{t}{' *' if t in DOM else ''} ({CH_.loc[t, 'cell']}, n={len(idx[b])})" for b, t in enumerate(TF21)] + [f"ATAC control (n={len(idx[K])})"]
fig, ax = plt.subplots(1, 2, figsize=(22, 10))
im = ax[0].imshow(PRES, cmap="Greys", vmin=0, vmax=1, aspect="auto"); ax[0].set_title("bulk ChIP peak presence (fraction of sites within +-250 bp)", fontsize=9)
ax[0].set_xticks(range(K)); ax[0].set_xticklabels(TF21, rotation=90, fontsize=7); ax[0].set_yticks(range(K + 1)); ax[0].set_yticklabels(lab, fontsize=7); plt.colorbar(im, ax=ax[0], shrink=.5)
V = S0.T; v = np.nanpercentile(np.abs(V), 98)
im = ax[1].imshow(V, cmap="RdBu_r", vmin=-v, vmax=v, aspect="auto")
ax[1].set_title("ours (21 TFs, depth-matched, minus pool) centre-flank score; box = own", fontsize=9)
ax[1].set_xticks(range(K)); ax[1].set_xticklabels([f"ours {t}" for t in TF21], rotation=90, fontsize=7); ax[1].set_yticks(range(K + 1)); ax[1].set_yticklabels(lab, fontsize=7)
for b in range(K):
    ax[1].add_patch(plt.Rectangle((b - .5, b - .5), 1, 1, fill=False, lw=1.5, color="k"))
    ax[1].text(b, b, f"{res['depth'][1][b]:.2f}", ha="center", va="center", fontsize=5)
plt.colorbar(im, ax=ax[1], shrink=.5)
p = res["depth"][2]
fig.suptitle(f"21-TF specificity (HEK293T single-cell vs HEK293/HEK293T bulk ChIP); numbers on diagonal = own-first rate; * = domain mark\n"
             f"diagonal p: all {p['p_all']:.3f}, no CTCF {p['p_noCTCF']:.3f}, sharp only {p['p_sharp']:.3f}, sharp no CTCF {p['p_sharp_noCTCF']:.3f}", fontsize=10)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_tornado_r23_21tf_agg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

Num, Pool = mats(1); OURS = np.log2((gaussian_filter1d(Num.astype(float), 3, axis=-1) + 1) / (gaussian_filter1d(Pool.astype(float), 3, axis=-1) + 1))
xc = np.linspace(-2, 2, 80); ncol = 6; nrow = int(np.ceil(K / ncol))
fig, ax = plt.subplots(nrow, ncol, figsize=(18, 3 * nrow), sharex=True)
for b, t in enumerate(TF21):
    a = ax.flat[b]
    for i in range(K):
        if i != b and len(idx[b]):
            a.plot(xc, OURS[i][idx[b]].mean(0), color="#bbbbbb", lw=.6)
    if len(idx[b]):
        a.plot(xc, OURS[b][idx[b]].mean(0), color="#b2182b", lw=1.5); a.plot(xc, OURS[b][blk == K].mean(0), color="#2166ac", lw=1, ls="--")
    a.set_title(f"{t} sites ({CH_.loc[t, 'cell']}, n={len(idx[b])}){' domain' if t in DOM else ''}\nown-first {res['depth'][1][b]:.2f}", fontsize=8); a.tick_params(labelsize=6)
for a in ax.flat[K:]:
    a.axis("off")
fig.suptitle("log2 ours/pool at each TF's unique ChIP sites, depth-matched; red = own TF, grey = other 20, blue dashed = own TF at ATAC control", fontsize=10)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_tornado_r23_21tf.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

# ---------------- 5. motif deviation (TFs with a HOCOMOCO motif) ----------------
At = pd.read_csv("/vast/som/xujie_lab/Ref/HEK293T/ATAC/HEK293T_ATAC_union3.bed.gz", sep="\t", header=None, usecols=[0, 1, 2]); At = At[At[0].isin(CH)].reset_index(drop=True)
pk_s = ((At[1] + At[2]) // 2).values.astype(np.int64); pk_c = At[0].values
tmp = bed(pd.DataFrame({0: pk_c, 1: np.maximum(pk_s - 250, 0), 2: pk_s + 250, 3: [f"s{i}" for i in range(len(pk_s))]}), "r23_seq.bed")
q = [x.split("\n", 1)[1].replace("\n", "").upper() for x in sh(f"bedtools getfasta -name -fi {FASTA} -bed {tmp}").split(">")[1:]]
gc, cpg = np.zeros(len(q)), np.zeros(len(q))
for i, x in enumerate(q):
    n = max(len(x) - x.count("N"), 1); g_, c_ = x.count("G"), x.count("C"); gc[i] = (g_ + c_) / n; cpg[i] = x.count("CG") * n / max(g_ * c_, 1)
bw = pyBigWig.open(str(ATAC_BW)); atac = np.array([np.nan_to_num(bw.stats(ci, int(max(x - 250, 0)), int(x + 250), type="mean")[0] or 0) for ci, x in zip(pk_c, pk_s)])
fa = O13 / "r23_atac.fa"
with open(fa, "w") as fh:
    for i, x in enumerate(q):
        fh.write(f">{i}\n{x}\n")
MT = [t for t in TF21 if t in MOTIF]; ANN = np.zeros((len(pk_s), len(MT)), bool)
for j, t in enumerate(MT):
    F = pd.read_csv(pd.io.common.StringIO(sh(f"fimo --text --thresh 1e-5 --motif {MOTIF[t]} {MEME_DB} {fa}")), sep="\t"); ANN[F.sequence_name.astype(int).unique(), j] = True
CNT = np.zeros((len(TF79), len(pk_s)), np.float32)
for k, t in enumerate(TF79):
    for ch in np.unique(pk_c):
        if ch in FIVE[t]:
            m = np.flatnonzero(pk_c == ch); v = FIVE[t][ch]; CNT[k, m] = np.searchsorted(v, pk_s[m] + 250) - np.searchsorted(v, pk_s[m] - 250)
frac = CNT.sum(0) / CNT.sum()
qb = lambda x, k: np.digitize(x, np.quantile(x, np.linspace(0, 1, k + 1)[1:-1]))  # noqa: E731
bins = qb(gc, 5) * 25 + qb(cpg, 5) * 5 + qb(atac, 5); members = {b: np.flatnonzero(bins == b) for b in np.unique(bins)}; r_ = np.random.default_rng(23)


def dev(ix):
    o = CNT[:, ix].sum(1); e = CNT.sum(1) * frac[ix].sum(); return (o - e) / np.maximum(e, 1e-9)


Z = np.zeros((len(TF79), len(MT)))
for j, t in enumerate(MT):
    ix = np.flatnonzero(ANN[:, j]); BG = [np.array([r_.choice(members[bins[i]]) for i in ix]) for _ in range(100)]
    d0 = dev(ix); db = np.stack([dev(b) for b in BG], 1); Z[:, j] = (d0 - db.mean(1)) / db.std(1)
ZD = pd.DataFrame(Z, TF79, [f"{t} motif" for t in MT]); ZD.to_csv(O13 / "r23_motifdev_z79.tsv", sep="\t", float_format="%.3f")
M = ZD.loc[MT].values
say("== motif deviation (GC x CpG o/e x ATAC matched), motif peaks " + str(dict(zip(MT, ANN.sum(0))))
    + "\nown TF rank among 79: " + str({t: int(1 + (Z[:, j] > ZD.loc[t].values[j]).sum()) for j, t in enumerate(MT)})
    + "\nown TF rank among the 11 motif TFs: " + str({t: int(1 + (M[:, j] > M[j, j]).sum()) for j, t in enumerate(MT)})
    + f"\ndiagonal p (11 x 11) {perm_p(M):.4f}; no CTCF {perm_p(M[1:, 1:]):.4f}\ntop 5 per motif:\n  "
    + "\n  ".join(f"{t}: " + ", ".join(f"{a} {b:.1f}" for a, b in ZD[f'{t} motif'].sort_values(ascending=False).head(5).items()) for t in MT))
fig, ax = plt.subplots(figsize=(8, 7)); v = np.abs(M).max()
ax.imshow(M, cmap="RdBu_r", vmin=-v, vmax=v); ax.set_xticks(range(len(MT))); ax.set_xticklabels([f"{t} motif" for t in MT], rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(MT))); ax.set_yticklabels([f"ours {t}" for t in MT], fontsize=8)
for i in range(len(MT)):
    for j in range(len(MT)):
        ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=6, fontweight="bold" if i == j else "normal")
ax.set_title("motif deviation z, background matched on GC, CpG o/e, ATAC (HEK293T ATAC peaks)", fontsize=9); fig.tight_layout()
[fig.savefig(FIG / f"fig2_r23_motifdev.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
(O13 / "r23_log.txt").write_text("\n".join(LOG)); say("done")
