#!/usr/bin/env python
"""Round 19 (round13/SPEC19.md): per-TF held-out-chromosome model, matched-background score, cell selection.
Own-block bootstrap + diagonal p for R17A and 14A rows; renders fig2_tornado_r19_{model,matchedbg,cellsel}{,_agg}."""
import sys
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyBigWig  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.neighbors import NearestNeighbors  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from r14_variants import CTR, FL, INP, LAB, O13, SD, TFS, distal_rows, hist, seqs, sh, sort_own, tss  # noqa: E402
from r13_common import PEAKS  # noqa: E402
from fig2_common import ATAC_BW, ROOT  # noqa: E402

pd.set_option("display.width", 250)
NB = 1000
P6, P5 = np.array(list(permutations(range(6)))), np.array(list(permutations(range(5))))
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
TRAIN = {f"chr{i}" for i in range(1, 12)}
TF79 = sorted(p.stem for p in (INP / "five").glob("*.npz"))
FRAG = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.{t}.bed.gz"
IDR = "/vast/som/xujie_lab/Ref/HEK293T/ATAC/source_peaks/HEK293T_OmniATAC_idr_optimal.narrowPeak.gz"
FIG = ROOT / "paper_figures/fig2/output"
SIZES = dict(pd.read_csv(ROOT / "downstream/cache/hg38.chrom.sizes", sep="\t", header=None).values)
rng = np.random.default_rng(19)
LOG = []


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); LOG.append(s)


# ---------------- stats ----------------
def st(M):
    n = len(M); return np.trace(M) / n - (M.sum() - np.trace(M)) / (n * n - n)


def perm_p(M):
    o = st(M); p6 = np.mean([st(M[:, p]) >= o - 1e-12 for p in P6])
    o5 = st(M[1:, 1:]); p5 = np.mean([st(M[1:, 1:][:, p]) >= o5 - 1e-12 for p in P5])
    return p6, p5


def boot(score, idx, tag):
    """score(list of 6 index arrays) -> 6x6 (rows = our track, cols = block). Bootstrap own-first over rows within blocks."""
    S0 = score(idx); p6, p5 = perm_p(S0); first = np.zeros(6); r = np.random.default_rng(1919)
    for _ in range(NB):
        S = score([r.choice(ix, len(ix), replace=True) for ix in idx]); first += np.array([np.argmax(S[i]) == i for i in range(6)])
    rk = [int(1 + (S0[i] > S0[i, i]).sum()) for i in range(6)]
    say(f"[{tag}] n {[len(i) for i in idx]}\n{pd.DataFrame(S0, TFS, TFS).round(3).to_string()}\n"
        f"own rank {dict(zip(TFS, rk))}; own-first {dict(zip(TFS, np.round(first / NB, 3)))}; diag p {p6:.4f}, no CTCF {p5:.3f}")
    pd.DataFrame(S0, TFS, TFS).to_csv(O13 / f"r19_{tag}_score.tsv", sep="\t", float_format="%.4f")
    return dict(variant=tag, p6=p6, p5=p5, **{f"rank_{t}": rk[i] for i, t in enumerate(TFS)},
                **{f"first_{t}": first[i] / NB for i, t in enumerate(TFS)})


def pool_score_fn(Num, Pool):
    nc, nf = Num[:, :, CTR].sum(2), Num[:, :, FL].sum(2); pc, pf = Pool[:, :, CTR].sum(2), Pool[:, :, FL].sum(2)
    def f(sel):
        return np.array([[np.log2((nc[i, s].sum() + .5) / (nf[i, s].sum() + .5)) - np.log2((pc[i, s].sum() + .5) / (pf[i, s].sum() + .5))
                          for s in sel] for i in range(6)])
    return f


# ---------------- data ----------------
FIVE = {t: dict(np.load(INP / "five" / f"{t}.npz")) for t in TF79}
TOT = {t: sum(len(v) for v in FIVE[t].values()) for t in TF79}


def counts79(c, s):
    return {t: hist(FIVE[t], c, s) for t in TF79}


def num_pool(C, T=None, own=None):
    """R17 numerator (6 TFs) and 78-TF pool scaled to each TF's depth; own overrides numerator counts/depths."""
    T = dict(TOT) if T is None else T; tot = sum(C.values()); tt = sum(T.values())
    Num = np.stack([C[t] if own is None else own[t] for t in TFS])
    NT = [T[t] if own is None else own[t + "_n"] for t in TFS]
    Pool = np.stack([(tot - C[t]) * NT[i] / (tt - T[t]) for i, t in enumerate(TFS)])
    return Num, Pool


def load_peaks(t):
    P = pd.read_csv(PEAKS[t], sep="\t", header=None); P = P[P[0].isin(CH)]
    sm = P[1] + P[9] if P.shape[1] >= 10 else (P[1] + P[2]) // 2
    return P[0].values, sm.values.astype(np.int64)


PK = {t: load_peaks(t) for t in TFS}

# rows
z = np.load(SD / "tornado17_A.npz", allow_pickle=True)
R17 = pd.DataFrame({"block": z["block"], "chrom": z["chrom"], "summit": z["summit"].astype(np.int64)})
CHIPIN = np.load(SD / "tornado17_A_input.npz", allow_pickle=True)["chip_in"]
rows = []
for b, t in enumerate(TFS):
    c, s = distal_rows(t, 0.05); c, s = c[:1000], s[:1000]; o = sort_own(t, c, s)
    rows.append(pd.DataFrame({"block": b, "chrom": c[o], "summit": s[o]}))
R14 = pd.concat(rows, ignore_index=True)
SETS = {"17A": R17, "14A": R14}
for V, R in SETS.items():
    say(f"{V}: rows {len(R)}, held-out (chr12-X) {int((~R.chrom.isin(TRAIN)).sum())}")

# 100 bp grids: our 6 TFs, ATAC
def grid_five(q):
    return {ch: np.bincount(q[ch] // 100, minlength=SIZES[ch] // 100 + 1).astype(np.float32) for ch in CH if ch in q}


G = {t: grid_five(FIVE[t]) for t in TFS}
bw = pyBigWig.open(str(ATAC_BW)); GA = {}
for ch in CH:
    n = SIZES[ch] // 100; v = np.nan_to_num(np.array(bw.stats(ch, 0, n * 100, nBins=n, type="mean"), float)).astype(np.float32)
    GA[ch] = np.r_[v, 0]
say("grids built")


def tiles(grid, c, s, scale=1.0):
    """20 x 100 bp tiles over +-1 kb around each position."""
    out = np.zeros((len(s), 20), np.float32)
    for ch in np.unique(c):
        if ch not in grid:
            continue
        m = np.flatnonzero(c == ch); g = grid[ch]; k = (s[m] // 100)[:, None] + np.arange(-10, 10)[None, :]
        ok = (k >= 0) & (k < len(g)); out[m] = np.where(ok, g[np.clip(k, 0, len(g) - 1)], 0)
    return np.log1p(out * scale)


def feats(t, c, s, kind):
    X = []
    if kind in ("full", "tf_only"):
        X.append(tiles(G[t], c, s, 1e6 / TOT[t]))
    if kind in ("full", "atac_only"):
        X.append(tiles(GA, c, s))
    return np.hstack(X)


def near_mask(c, s, oc, os_, w):
    out = np.zeros(len(s), bool)
    for ch in np.unique(c):
        m = np.flatnonzero(c == ch); q = np.sort(os_[oc == ch])
        if not len(q):
            continue
        k = np.searchsorted(q, s[m]); d = np.minimum(np.abs(s[m] - q[np.clip(k - 1, 0, len(q) - 1)]), np.abs(q[np.clip(k, 0, len(q) - 1)] - s[m]))
        out[m] = d <= w
    return out


# union of our 79-TF peaks (summits) and IDR ATAC summits
U = []
for t in TF79:
    L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=[0, 1, 8, 9]); L = L[(L[8] >= 1.30103) & L[0].isin(CH)]
    U.append(pd.DataFrame({"c": L[0].values, "s": (L[1] + L[9]).values}))
U = pd.concat(U); U["k"] = U.s // 500; U = U.drop_duplicates(["c", "k"])
UC, US = U.c.values, U.s.values.astype(np.int64)
I = pd.read_csv(IDR, sep="\t", header=None, usecols=[0, 1, 9]); I = I[I[0].isin(CH)]
IC, IS = I[0].values, (I[1] + I[9]).values.astype(np.int64)
say(f"79-TF union summits {len(US)}; IDR ATAC summits {len(IS)}")
allc = np.concatenate([PK[t][0] for t in TFS]); alls = np.concatenate([PK[t][1] for t in TFS])
RES = []


# ================= arm 1: model =================
def sample(t, chroms):
    pc, ps = PK[t]; m = np.isin(pc, list(chroms)); pc, ps = pc[m], ps[m]
    # random genome bins (3x positives), length-weighted
    ln = np.array([SIZES[ch] for ch in sorted(chroms)], float); n = 3 * len(ps)
    rc = rng.choice(sorted(chroms), n, p=ln / ln.sum()); rs = (rng.random(n) * np.array([SIZES[x] for x in rc])).astype(np.int64)
    oc = np.concatenate([PK[u][0] for u in TFS if u != t]); os_ = np.concatenate([PK[u][1] for u in TFS if u != t])
    neg_c, neg_s, kinds = [rc], [rs], [np.full(n, "random")]
    for nm, (cc, ss) in (("other5", (oc, os_)), ("atac", (IC, IS)), ("union79", (UC, US))):
        m = np.isin(cc, list(chroms)); cc, ss = cc[m], ss[m]
        if len(ss) > 20000:
            k = rng.choice(len(ss), 20000, replace=False); cc, ss = cc[k], ss[k]
        neg_c.append(cc); neg_s.append(ss); kinds.append(np.full(len(ss), nm))
    nc, ns, nk = np.concatenate(neg_c), np.concatenate(neg_s), np.concatenate(kinds)
    keep = ~near_mask(nc, ns, pc, ps, 500); nc, ns, nk = nc[keep], ns[keep], nk[keep]
    c = np.concatenate([pc, nc]); s = np.concatenate([ps, ns]); y = np.r_[np.ones(len(ps)), np.zeros(len(ns))]
    return c, s, y, np.r_[np.full(len(ps), "pos"), nk]


TEST = set(CH) - TRAIN
MODELS, auc = {}, []
for t in TFS:
    ctr, s_tr, ytr, _ = sample(t, TRAIN); cte, s_te, yte, kte = sample(t, TEST)
    for kind in ("full", "atac_only", "tf_only"):
        M = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))
        M.fit(feats(t, ctr, s_tr, kind), ytr); MODELS[(t, kind)] = M
        p = M.predict_proba(feats(t, cte, s_te, kind))[:, 1]; sp_ = np.isin(kte, ["pos", "other5"])
        auc.append(dict(TF=t, model=kind, n_pos_train=int(ytr.sum()), n_pos_test=int(yte.sum()),
                        auroc_heldout=roc_auc_score(yte, p), auroc_vs_other5=roc_auc_score(yte[sp_], p[sp_])))
A = pd.DataFrame(auc); A.to_csv(O13 / "r19_model_auroc.tsv", sep="\t", index=False, float_format="%.3f"); say(A.round(3).to_string(index=False))

OFF = np.arange(-10, 11) * 200; CEN = OFF == 0; FAR = np.abs(OFF) >= 1200
MODPROF = {}
for V, R in SETS.items():
    h = ~R.chrom.isin(TRAIN).values; Rh = R[h]; c, s, blk = Rh.chrom.values, Rh.summit.values, Rh.block.values.astype(int)
    idx = [np.flatnonzero(blk == b) for b in range(6)]
    # baseline: R17 pool78 score on the same held-out rows
    Num, Pool = num_pool(counts79(c, s)); RES.append(dict(rows=V, **boot(pool_score_fn(Num, Pool), idx, f"{V}_heldout_baseline_pool78")))
    for kind in ("full", "atac_only", "tf_only"):
        P = np.zeros((6, len(s), len(OFF)), np.float32)
        for i, t in enumerate(TFS):
            for j, o in enumerate(OFF):
                P[i, :, j] = MODELS[(t, kind)].predict_proba(feats(t, c, s + o, kind))[:, 1]
        mc, mf = P[:, :, CEN].mean(2), P[:, :, FAR].mean(2)
        RES.append(dict(rows=V, **boot(lambda sel: np.array([[mc[i, x].mean() - mf[i, x].mean() for x in sel] for i in range(6)]),
                                       idx, f"{V}_model_{kind}")))
        if V == "17A":
            MODPROF[kind] = (P, h)

# ================= arm 2: matched background =================
bc, bs = UC, US
keep = ~near_mask(bc, bs, allc, alls, 250)
tdf = pd.read_csv(tss, sep="\t", header=None); keep &= ~near_mask(bc, bs, tdf[0].values, tdf[1].values.astype(np.int64), 2000)
bc, bs = bc[keep], bs[keep]
if len(bs) > 100000:
    k = rng.choice(len(bs), 100000, replace=False); bc, bs = bc[k], bs[k]
say(f"matched-background candidates {len(bs)}")


def gc_atac(c, s):
    q = seqs(c, s - 250, s + 250)
    gc = np.array([(x.count("G") + x.count("C")) / max(len(x) - x.count("N"), 1) for x in q])
    at = np.array([np.nan_to_num(bw.stats(ci, int(max(x - 250, 0)), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
    return gc, at


bgc, bga = gc_atac(bc, bs)
Hb = {t: hist(FIVE[t], bc, bs) for t in TFS}
MBPROF = None
for V, R in SETS.items():
    c, s, blk = R.chrom.values, R.summit.values, R.block.values.astype(int); rgc, rat = gc_atac(c, s)
    F = np.c_[np.r_[bgc, rgc], np.log1p(np.r_[bga, rat])]; mu_, sd_ = F[:len(bs)].mean(0), F[:len(bs)].std(0)
    nn = NearestNeighbors(n_neighbors=50).fit((F[:len(bs)] - mu_) / sd_); _, nb = nn.kneighbors((F[len(bs):] - mu_) / sd_)
    say(f"[{V}] matched GC rows {rgc.mean():.3f} vs bg {bgc[nb].mean():.3f}; ATAC rows {rat.mean():.2f} vs bg {bga[nb].mean():.2f}")
    X = np.stack([hist(FIVE[t], c, s) for t in TFS])
    xc = X[:, :, CTR].sum(2); bcen = np.stack([Hb[t][:, CTR].sum(1) for t in TFS])
    mu = bcen[:, nb].mean(2); var = bcen[:, nb].var(2)
    m6 = blk < 6; idx = [np.flatnonzero(blk == b) for b in range(6)]
    RES.append(dict(rows=V, **boot(lambda sel: np.array([[np.log2((xc[i, x].sum() + 1) / (mu[i, x].sum() + 1)) for x in sel] for i in range(6)]),
                                   idx, f"{V}_matchedbg")))
    Z = np.array([[(xc[i, x].sum() - mu[i, x].sum()) / np.sqrt(var[i, x].sum() + mu[i, x].sum() + 1e-9) for x in idx] for i in range(6)])
    pd.DataFrame(Z, TFS, TFS).to_csv(O13 / f"r19_{V}_matchedbg_z.tsv", sep="\t", float_format="%.2f")
    say(f"[{V}_matchedbg] z (not ranked)\n{pd.DataFrame(Z, TFS, TFS).round(1).to_string()}")
    if V == "17A":
        bprof = np.stack([Hb[t][nb].mean(1) for t in TFS])
        g = lambda A: gaussian_filter1d(A.astype(float), 3, axis=-1)
        MBPROF = np.log2((g(X) + 1) / (g(bprof) + 1))

# ================= arm 3: cell selection =================
def frag(t):
    B = pd.read_csv(FRAG.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "a", "b", "cell", "st"])
    B = B[B.c.isin(CH)]; B["p"] = np.where(B.st == "+", B.a, B.b - 1); return B[["c", "p", "cell"]]


FR = {t: frag(t) for t in TFS}
CSPROF = None; cellrep = []
for V, R in SETS.items():
    h = ~R.chrom.isin(TRAIN).values; Rh = R[h]; c, s, blk = Rh.chrom.values, Rh.summit.values, Rh.block.values.astype(int)
    idx = [np.flatnonzero(blk == b) for b in range(6)]; C = counts79(c, s)
    own = {"all": {}, "sel": {}, "rand": {}}
    for i, t in enumerate(TFS):
        B = FR[t]; tr = R[(R.block == i) & R.chrom.isin(TRAIN)]
        hit = near_mask(B.c.values, B.p.values.astype(np.int64), tr.chrom.values, tr.summit.values.astype(np.int64), 250)
        n = B[hit].groupby("cell").size(); cells = set(n[n >= 2].index); allcells = B.cell.unique()
        rc = set(np.random.default_rng(7 + i).choice(allcells, len(cells), replace=False))
        for nm, mk in (("all", np.ones(len(B), bool)), ("sel", B.cell.isin(cells).values), ("rand", B.cell.isin(rc).values)):
            Bk = B[mk]; q = {ch: np.sort(g.p.values.astype(np.int64)) for ch, g in Bk.groupby("c")}
            own[nm][t] = hist(q, c, s); own[nm][t + "_n"] = len(Bk)
        cellrep.append(dict(rows=V, TF=t, cells_total=len(allcells), cells_kept=len(cells), reads_total=own["all"][t + "_n"], reads_kept=own["sel"][t + "_n"]))
    for nm in ("all", "sel", "rand"):
        Num, Pool = num_pool(C, own=own[nm]); RES.append(dict(rows=V, **boot(pool_score_fn(Num, Pool), idx, f"{V}_cellsel_{nm}")))
        if V == "17A" and nm == "sel":
            g = lambda A: gaussian_filter1d(A.astype(float), 3, axis=-1); CSPROF = (np.log2((g(Num) + 1) / (g(Pool) + 1)), h)
CR = pd.DataFrame(cellrep); CR.to_csv(O13 / "r19_cellsel_cells.tsv", sep="\t", index=False); say(CR.to_string(index=False))

# ================= summary table =================
T = pd.DataFrame(RES); T.to_csv(O13 / "r19_summary.tsv", sep="\t", index=False, float_format="%.4f")
cols = ["rows", "variant"] + [f"first_{t}" for t in TFS] + ["p6", "p5"]
say("\nSUMMARY\n" + T[cols].round(3).to_string(index=False))
(O13 / "r19_log.txt").write_text("\n".join(LOG))

# ================= renders (R17A) =================
BN = [f"{t} ChIP-specific" for t in TFS] + ["random ATAC control"]


def render(name, ours, h, x, ylab):
    blk = R17.block.values[h]; ci = CHIPIN[:, h]; xc = np.linspace(-2, 2, 80)
    order = np.argsort(blk, kind="stable"); blk = blk[order]; ci = ci[:, order]; ours = ours[:, order]
    bnd = np.r_[0, np.cumsum(np.bincount(blk, minlength=7))]
    fig, ax = plt.subplots(1, 12, figsize=(15, 9), sharey=True)
    for j in range(12):
        A = ci[j] if j < 6 else ours[j - 6]; v = np.nanpercentile(np.abs(A), 98) or 1; neg = np.nanmin(A) < 0
        ax[j].imshow(A, aspect="auto", cmap="RdBu_r" if neg else "Reds", vmin=-v if neg else 0, vmax=v, interpolation="nearest")
        for y in bnd[1:-1]:
            ax[j].axhline(y - .5, color="k", lw=.6)
        ax[j].set_title(("ChIP/input\n" if j < 6 else ylab + "\n") + TFS[j % 6], fontsize=8); ax[j].set_xticks([])
    ax[0].set_yticks((bnd[:-1] + bnd[1:]) / 2); ax[0].set_yticklabels([f"{BN[b]} (n={bnd[b + 1] - bnd[b]})" for b in range(7)], fontsize=7)
    fig.tight_layout(); [fig.savefig(FIG / f"fig2_tornado_r19_{name}.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
    fig, ax = plt.subplots(7, 12, figsize=(16, 9), sharex=True)
    for b in range(7):
        m = blk == b
        for j in range(12):
            A = ci[j] if j < 6 else ours[j - 6]; xx = xc if j < 6 else x
            if m.any():
                ax[b, j].plot(xx, np.nanmean(A[m], 0), color="#b2182b" if (j % 6) == b else "#444444", lw=1.2)
            ax[b, j].tick_params(labelsize=5)
            if b == 0:
                ax[b, j].set_title(("ChIP/input " if j < 6 else ylab + " ") + TFS[j % 6], fontsize=7)
            if j == 0:
                ax[b, j].set_ylabel(BN[b], fontsize=6, rotation=0, ha="right")
    for j in range(12):  # shared y per column
        lim = [min(a.get_ylim()[0] for a in ax[:, j]), max(a.get_ylim()[1] for a in ax[:, j])]
        [a.set_ylim(lim) for a in ax[:, j]]
    fig.suptitle(f"R17A rows, {ylab}; red = own block", fontsize=9); fig.tight_layout()
    [fig.savefig(FIG / f"fig2_tornado_r19_{name}_agg.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)


P, h = MODPROF["full"]; render("model", P, h, OFF / 1000, "model P (held-out chr)")
render("matchedbg", MBPROF, np.ones(len(R17), bool), np.linspace(-2, 2, 80), "log2 ours/matched bg")
Pc, h = CSPROF; render("cellsel", Pc, h, np.linspace(-2, 2, 80), "log2 sel. cells/pool (held-out chr)")
say("done")
