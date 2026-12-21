#!/usr/bin/env python
"""Round 24e (round13/SPEC24.md 5): tornados at the round 24 ChIP-differential (forward) and our-raw-differential
(opposite) shared regions; R17A scoring (our TF minus 78-TF pool, own-first bootstrap, diagonal permutation p)."""
import subprocess
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from r14_variants import CTR, FL, INP, O13, SD, TFS, hist  # noqa: E402
from r13_common import imp_setup  # noqa: E402
from r11_common import SAMPLES  # noqa: E402
from fig2_common import ROOT  # noqa: E402

pd.set_option("display.width", 250)
O24 = O13 / "r24"; FIG = ROOT / "paper_figures/fig2/output"
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
COL = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02", "#666666"]
LOG = []
PREFIX = "fig2_tornado_r24_"   # rounds that import this module set their own


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


def sh(c):
    return subprocess.run(c, shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout


def bed(df, name):
    f = O24 / name; df.to_csv(f, sep="\t", header=False, index=False); return f


R = pd.read_csv(O24 / "regions.tsv", sep="\t")
FIVE = {t: dict(np.load(INP / "five" / f"{t}.npz")) for t in TF79}
TOT = {t: sum(len(v) for v in FIVE[t].values()) for t in TF79}
z = np.load(SD / "tornado17_A.npz", allow_pickle=True)
CTRL = pd.DataFrame({"block": z["block"], "chrom": z["chrom"], "summit": z["summit"].astype(np.int64)})
CTRL = CTRL[CTRL.block == 6].assign(region="ATAC control", padj=np.nan, lfc=np.nan)


def select(arm):
    D = {t: pd.read_csv(O24 / f"deseq2_{arm}_{t}.tsv.gz", sep="\t") for t in TFS}
    L = np.stack([np.nan_to_num(D[t].lfc.values) for t in TFS], 1); Pa = np.stack([np.nan_to_num(D[t].padj.values, nan=1.0) for t in TFS], 1)
    hit = (Pa < .05) & (L > 1); multi = hit.sum(1) > 1; own = np.where(hit, L, -np.inf).argmax(1)
    pri, sec = ("chip", "raw") if arm == "chip" else ("raw", "chip")
    rows, n = [], []
    for b, t in enumerate(TFS):
        k = np.flatnonzero(hit.any(1) & (own == b)); k = k[np.argsort(Pa[k, b], kind="stable")][:1500]
        s1, s2 = R[f"{pri}_summit_{t}"].values[k], R[f"{sec}_summit_{t}"].values[k]
        mid = ((R.start.values[k] + R.end.values[k]) // 2).astype(float)
        s = np.where(np.isnan(s1), np.where(np.isnan(s2), mid, s2), s1).astype(np.int64)
        rows.append(pd.DataFrame({"block": b, "chrom": R.chrom.values[k], "summit": s, "region": R.id.values[k], "padj": Pa[k, b], "lfc": L[k, b]}))
        n.append(dict(arm=arm, TF=t, hits=int(hit[:, b].sum()), hits_1e5=int(((Pa[:, b] < 1e-5) & (L[:, b] > 1)).sum()),
                      hit_also_other_TF=int((hit[:, b] & multi).sum()), assigned=int((hit.any(1) & (own == b)).sum()), used=len(k),
                      centred_on_own_summit=int((~np.isnan(s1)).sum())))
    rows.append(CTRL)
    return pd.concat(rows, ignore_index=True), n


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


def chip_input(c, s, name):
    bf = bed(pd.DataFrame({0: c, 1: np.maximum(s - 2200, 0), 2: s + 2200}).sort_values([0, 1]), f"r24_reads_{name}.bed")
    out = np.zeros((6, len(s), 80), np.float32); lab = []
    for i, t in enumerate(TFS):
        hc, dc = 0, 0
        for (tt, _, b_) in SAMPLES:
            if tt == t:
                hc = hc + hist(ends(str(b_), bf), c, s); dc += depth(str(b_))
        say(f"[{name}] {t} ChIP: rows with 0 reads in +-2 kb {(hc.sum(1) == 0).mean():.4f}")
        if t in INPUT:
            hi_, di = 0, 0
            for b_ in INPUT[t]:
                hi_ = hi_ + hist(ends(b_, bf), c, s); di += depth(b_)
            out[i] = np.log2((g(hc) + 1) / (g(hi_) * dc / di + 1)); lab.append(f"{t} ChIP/input")
        else:
            out[i] = np.log2(g(hc) * 1e6 / dc + 1); lab.append(f"{t} ChIP log2 CPM")
    return out, lab


def imp79(c, s, K=10):
    I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]
    b0 = np.array([off[x][0] for x in c]) + s // 1000; lo0 = np.array([off[x][0] for x in c]); nb = np.array([off[x][1] for x in c])
    hb = b0[:, None] + np.arange(-K, K + 1)[None, :]; ok = (hb >= lo0[:, None]) & (hb < (lo0 + nb)[:, None]); hb = np.clip(hb, 0, N - 1)
    M = sp.load_npz(INP / "imp79_mdrop5.npz").tocsr(); out = np.full((len(I["tf79"]), len(s), 2 * K + 1), np.nan, np.float32)
    for k in range(len(I["tf79"])):
        v = M[k].toarray().ravel() / I["ncell"][k]; out[k] = np.where(ok & fmask[hb], v[hb], np.nan)
    return out, I["tf79"]


def stats(nc, nf, pc, pf, idx, eps):
    """nc..pf: 6 x rows (our TF centre / flank, pool centre / flank); idx: row index per block. Blocks with <5 rows left out."""
    pres = [b for b in range(6) if len(idx[b]) >= 5]
    def score(sel):
        return np.array([[np.log2((nc[i, x].sum() + eps) / (nf[i, x].sum() + eps)) - np.log2((pc[i, x].sum() + eps) / (pf[i, x].sum() + eps))
                          for x in sel] for i in pres])
    out = dict(pres=pres, S0=None, first={}, rank={}, p=np.nan, p_noCTCF=np.nan)
    if len(pres) < 2:
        return out
    S0 = score([idx[b] for b in pres]); first = np.zeros(len(pres)); r_ = np.random.default_rng(2222)
    for _ in range(1000):
        S = score([r_.choice(idx[b], len(idx[b]), replace=True) for b in pres]); first += np.array([np.argmax(S[j]) == j for j in range(len(pres))])
    def stt(M):
        n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)
    def pp(M):
        if len(M) < 2:
            return np.nan
        o = stt(M); return float(np.mean([stt(M[np.ix_(range(len(M)), q)]) >= o - 1e-12 for q in map(list, permutations(range(len(M))))]))
    nc_ = [j for j, b in enumerate(pres) if b != 0]
    out.update(S0=S0, first={TFS[b]: first[j] / 1000 for j, b in enumerate(pres)}, rank={TFS[b]: int(1 + (S0[j] > S0[j, j]).sum()) for j, b in enumerate(pres)},
               p=pp(S0), p_noCTCF=pp(S0[np.ix_(nc_, nc_)]))
    return out


def spread(y, gap):
    o = np.argsort(-y); yy = y[o].copy()
    for k in range(1, len(yy)):
        yy[k] = min(yy[k], yy[k - 1] - gap)
    if len(yy) and yy[-1] < gap / 2:
        yy += gap / 2 - yy[-1]
    for k in range(len(yy) - 2, -1, -1):
        yy[k] = max(yy[k], yy[k + 1] + gap)
    out = np.empty_like(y); out[o] = yy; return out


def heat(name, title, blk, cols, order):
    nb = [int((blk == b).sum()) for b in range(7)]; edges = np.r_[0, np.cumsum(nb)]; n = edges[-1]
    fig = plt.figure(figsize=(2.2 + 1.05 * len(cols), 11)); L, W = 1.9 / (2.2 + 1.05 * len(cols)), 0.97 / (2.2 + 1.05 * len(cols))
    for j, (lab, A, cm, lim, xl, _) in enumerate(cols):
        ax = fig.add_axes([L + j * W * 1.08, 0.08, W, 0.82]); cmap = plt.get_cmap(cm).copy(); cmap.set_bad("#d9d9d9")
        im = ax.imshow(A[order], aspect="auto", interpolation="nearest", cmap=cmap, vmin=lim[0], vmax=lim[1])
        for e in edges[1:-1]:
            ax.axhline(e - .5, color="k", lw=.5)
        ax.set_xticks([0, A.shape[1] / 2 - .5, A.shape[1] - 1]); ax.set_xticklabels([f"-{xl}", "0", f"+{xl}"], fontsize=5); ax.set_yticks([])
        ax.set_title(lab.replace(" ", "\n", 1), fontsize=6.5)
        cb = fig.add_axes([L + j * W * 1.08 + W * .15, 0.04, W * .7, 0.008]); fig.colorbar(im, cax=cb, orientation="horizontal"); cb.tick_params(labelsize=4.5)
        if j == 0:
            names = [f"{t} diff." for t in TFS] + ["ATAC control"]
            bs = [b for b in range(7) if nb[b] > 0]; y0 = np.array([1 - (edges[b] + edges[b + 1]) / 2 / n for b in bs]); y1 = spread(y0, 0.035)
            for b, a0, a1 in zip(bs, y0, y1):
                ax.text(-0.2, a1, f"{names[b]}\n(n = {nb[b]:,})", transform=ax.transAxes, ha="right", va="center", fontsize=6, color=COL[b])
                if abs(a1 - a0) > 1e-3:
                    ax.annotate("", xy=(-0.01, a0), xytext=(-0.19, a1), xycoords="axes fraction", textcoords="axes fraction",
                                arrowprops=dict(arrowstyle="-", lw=.3, color=COL[b]), annotation_clip=False)
    fig.suptitle(title, fontsize=8.5, y=0.975)
    [fig.savefig(FIG / f"{PREFIX}{name}.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)


def agg(name, title, blk, cols):
    nbk = [b for b in range(7) if (blk == b).any()]
    fig, ax = plt.subplots(len(nbk), len(cols), figsize=(1.35 * len(cols) + 1, 1.2 * len(nbk) + 1), squeeze=False)
    for r, b in enumerate(nbk):
        for j, (lab, A, _, _, xl, trk) in enumerate(cols):
            xv = float(xl.split()[0]); x = np.linspace(-xv, xv, A.shape[1]); own = b < 6 and trk == b
            ax[r, j].plot(x, np.nanmean(A[blk == b], 0), color="#b2182b" if own else "#444444", lw=1.1); ax[r, j].tick_params(labelsize=4.5)
            if r == 0:
                ax[r, j].set_title(lab.replace(" ", "\n", 1), fontsize=6)
            if j == 0:
                ax[r, j].set_ylabel(f"{(TFS + ['ATAC'])[b]} {'diff.' if b < 6 else 'control'}\n(n={(blk == b).sum()})", fontsize=6, rotation=0, ha="right", va="center")
    for j in range(len(cols)):
        lo, hi = min(a.get_ylim()[0] for a in ax[:, j]), max(a.get_ylim()[1] for a in ax[:, j]); [a.set_ylim(lo, hi) for a in ax[:, j]]
    fig.suptitle(title + "; red = own block", fontsize=8); fig.tight_layout()
    [fig.savefig(FIG / f"{PREFIX}{name}_agg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)


def chip_p(CM, pres):
    """diagonal permutation p of the bulk ChIP centre-flank matrix (rows = ChIP of block, cols = blocks), present blocks only."""
    if len(pres) < 2:
        return np.nan
    M = CM[np.ix_(pres, pres)]
    def stt(A):
        n = len(A); return np.trace(A) / n - (A.sum() - np.trace(A)) / (n * n - n)
    o = stt(M); return float(np.mean([stt(M[:, list(q)]) >= o - 1e-12 for q in permutations(range(len(M)))]))


def save_heat(name, title, ttl, blk, cols, order):
    """Save everything heat()/agg() draw, so a figure can be relabelled without recomputing reads."""
    meta = [(c[0], c[2], float(c[3][0]), float(c[3][1]), c[4], int(c[5])) for c in cols]
    np.savez_compressed(O24 / f"heat_{name}.npz", title=title, ttl=ttl, blk=blk, order=order, meta=np.array(meta, dtype=object),
                        **{f"m{i}": np.asarray(c[1], dtype=np.float32) for i, c in enumerate(cols)})


def replot(name, title=None, ttl=None, prefix=None):
    """Redraw a saved tornado (heat + agg) from heat_{name}.npz; optionally replace the title (first line) and/or prefix."""
    global PREFIX
    z = np.load(O24 / f"heat_{name}.npz", allow_pickle=True); old_t, old_ttl = str(z["title"]), str(z["ttl"])
    ttl = ttl or old_ttl; title = title or (ttl + old_t[len(old_ttl):])
    cols = [(m[0], z[f"m{i}"], m[1], (m[2], m[3]), m[4], int(m[5])) for i, m in enumerate(z["meta"])]
    if prefix:
        PREFIX = prefix
    heat(name, title, z["blk"], cols, z["order"]); agg(name, ttl, z["blk"], cols)

def run(name, Rw, ttl, with_imp, summ, sub=None):
    Rw.to_csv(O24 / f"r24_rows_{name}.tsv", sep="\t", index=False)
    c, s, blk = Rw.chrom.values, Rw.summit.values.astype(np.int64), Rw.block.values.astype(int)
    idx = [np.flatnonzero(blk == b) for b in range(6)]
    C = {t: hist(FIVE[t], c, s) for t in TF79}; tot, tt = sum(C.values()), sum(TOT.values())
    Num = np.stack([C[t] for t in TFS]); Pool = np.stack([(tot - C[t]) * TOT[t] / (tt - TOT[t]) for t in TFS])
    st_raw = stats(Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2), idx, .5)
    CI, lab = chip_input(c, s, name)
    CM = np.array([[np.nanmean(CI[i][blk == b][:, CTR]) - np.nanmean(CI[i][blk == b][:, FL]) if (blk == b).any() else np.nan for b in range(7)] for i in range(6)])
    pres = [b for b in range(6) if len(idx[b]) >= 5]; cp = chip_p(CM, pres); cpn = chip_p(CM, [b for b in pres if b != 0])
    say(f"[{name}] bulk ChIP centre - flank per block (rows = ChIP track)\n" + pd.DataFrame(CM, lab, [f"{t} diff" for t in TFS] + ["control"]).round(2).to_string()
        + f"\nbulk ChIP own-block diagonal p {cp:.4f}, no CTCF {cpn:.4f}")
    OURS = np.log2((g(Num) + 1) / (g(Pool) + 1))
    cols = [(lab[i], CI[i], "RdBu_r", (-np.nanpercentile(np.abs(CI[i]), 99), np.nanpercentile(np.abs(CI[i]), 99)), "2 kb", i) for i in range(6)]
    cols += [(f"{t} ours/pool", OURS[i], "RdBu_r", (-np.nanpercentile(np.abs(OURS[i]), 99.5), np.nanpercentile(np.abs(OURS[i]), 99.5)), "2 kb", i) for i, t in enumerate(TFS)]
    st_imp = None
    if with_imp:
        IM, t79 = imp79(c, s); ki = [t79.index(t) for t in TFS]; K = 10; fl = np.r_[0:4, 17:21]
        PoolI = np.stack([np.nanmean(np.delete(IM, k, 0), 0) for k in ki]); OwnI = IM[ki]
        st_imp = stats(np.nan_to_num(OwnI[:, :, K]), np.nan_to_num(np.nanmean(OwnI[:, :, fl], 2)), np.nan_to_num(PoolI[:, :, K]),
                       np.nan_to_num(np.nanmean(PoolI[:, :, fl], 2)), idx, 1e-3)
        cols += [(f"{t} imputed", OwnI[i], "Blues", (0, np.nanpercentile(OwnI[i], 99)), "10 kb", i) for i, t in enumerate(TFS)]
    order = np.concatenate([np.flatnonzero(blk == b)[np.argsort(-np.nanmean(CI[b][blk == b][:, CTR], 1), kind="stable")] for b in range(6)] + [np.flatnonzero(blk == 6)])
    for nm, stt_ in (("raw", st_raw), ("imputed", st_imp)):
        if stt_ is None:
            continue
        if stt_["S0"] is not None:
            pr = [TFS[b] for b in stt_["pres"]]
            say(f"[{name} {nm}] score (rows = our TF, cols = block)\n{pd.DataFrame(stt_['S0'], pr, pr).round(3).to_string()}\n"
                f"own-first {dict((k, round(v, 3)) for k, v in stt_['first'].items())}; own rank {stt_['rank']}; p {stt_['p']:.4f}, no CTCF {stt_['p_noCTCF']:.4f}")
        else:
            say(f"[{name} {nm}] fewer than 2 blocks with >=5 rows; no statistics")
        for t in TFS:
            b = TFS.index(t)
            summ.append(dict(rows=name, tracks=nm, TF=t, n=len(idx[b]), own_first=stt_["first"].get(t, np.nan), own_rank=stt_["rank"].get(t, np.nan),
                             chip_own_rank=int(1 + (CM[b, :6][~np.isnan(CM[b, :6])] > CM[b, b]).sum()) if len(idx[b]) else np.nan,
                             p=stt_["p"], p_noCTCF=stt_["p_noCTCF"], chip_diag_p=cp, chip_diag_p_noCTCF=cpn))
    fr = st_raw["first"]; cap = ", ".join(f"{t} {fr[t]:.2f}" for t in fr) if fr else "n/a"
    line2 = sub(CI, blk) if sub else (f"bulk ChIP/input (left), our TF / 78-TF pool{', our imputed Mdrop5' if with_imp else ''}; own-first {cap}; p {st_raw['p']:.3f}, no CTCF {st_raw['p_noCTCF']:.3f}")
    save_heat(name, f"{ttl}\n{line2}", ttl, blk, cols, order)
    heat(name, f"{ttl}\n{line2}", blk, cols, order)
    agg(name, ttl, blk, cols)
    ret = dict(CI=CI, blk=blk, raw=(Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2), Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2), .5))
    if with_imp:
        ret["imputed"] = tuple(np.nan_to_num(x) for x in (OwnI[:, :, K], np.nanmean(OwnI[:, :, fl], 2), PoolI[:, :, K], np.nanmean(PoolI[:, :, fl], 2))) + (1e-3,)
    return ret


TTL = {"chip": "Round 24 forward: ChIP-differential shared regions (ChIP union x our raw union; DESeq2 padj<0.05, LFC>1)",
       "raw": "Round 24 opposite: our-raw-differential shared regions (3 random cell groups per TF; DESeq2 padj<0.05, LFC>1)"}
if __name__ == "__main__":
    summ, NN = [], []
    for arm, name in (("chip", "chipdiff"), ("raw", "rawdiff")):
        Rw, n = select(arm); NN += n
        say(f"== {name}\n" + pd.DataFrame(n).to_string(index=False))
        run(name, Rw, TTL[arm], arm == "chip", summ)
    pd.DataFrame(NN).to_csv(O24 / "r24_hits.tsv", sep="\t", index=False)
    S = pd.DataFrame(summ); S.to_csv(O24 / "r24_summary.tsv", sep="\t", index=False, float_format="%.4f"); say(S.to_string(index=False))
    (O24 / "r24e_log.txt").write_text("\n".join(LOG)); say("done")
