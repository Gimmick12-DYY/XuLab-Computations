#!/usr/bin/env python
"""Round 20 part B rerun + renders (round13/SPEC20.md): A per-cell classifier, B genome-wide motif-instance deviation (matched background),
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


def seqs(c, a, b):  # private tmp file (r14_variants.seqs shares r14_tmp.bed across jobs)
    tmp = O13 / "r20b_tmp.bed"; pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: [f"s{i}" for i in range(len(c))]}).to_csv(tmp, sep="\t", header=False, index=False)
    out = subprocess.run(f"bedtools getfasta -name -fi {FASTA} -bed {tmp}", shell=True, check=True, capture_output=True, text=True, executable="/bin/bash").stdout.split(">")[1:]
    return [x.split("\n", 1)[1].replace("\n", "").upper() for x in out]


FIVE_DD, FR6 = {}, {}
for t in TF79:
    D = frag(t).drop_duplicates(["cell", "c", "p", "st"]); FIVE_DD[t] = {ch: np.sort(g.p.values) for ch, g in D.groupby("c")}
    if t in TFS:
        FR6[t] = D
DR = pd.read_csv(O13 / "r20_dup_rate.tsv", sep="\t"); DD = pd.read_csv(O13 / "r20_dedup_ownfirst.tsv", sep="\t")
CL = pd.read_csv(O13 / "r20_classifier.tsv", sep="\t")
CE = pd.read_csv(O13 / "r20_cell_features.tsv.gz", sep="\t", index_col=0)
n_min = CE.TF.value_counts().min(); BAL = pd.concat([g.sample(n_min, random_state=1) for _, g in CE.groupby("TF")])
y = BAL.TF.map({t: i for i, t in enumerate(TFS)}).values
FEATS = {"chip_sets": [f"R17A_{t}" for t in TFS] + [f"14A_{t}" for t in TFS],
         "control_sets": [f"rand{k}" for k in range(6)] + ["ATACctrl"], "depth_only": []}


def X_of(cols):
    X = [np.log10(BAL.total.values)[:, None]]
    if cols:
        X.append(BAL[cols].values / BAL.total.values[:, None] * 1e3)
    return np.hstack(X)


def cv_pred(X, yy, seed=0):
    pr = np.zeros(len(yy), int)
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, yy):
        M = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)); M.fit(X[tr], yy[tr]); pr[te] = M.predict(X[te])
    return pr


def conf(yy, pr):
    M = np.zeros((6, 6)); np.add.at(M, (yy, pr), 1); return M / M.sum(1, keepdims=True)


CONF = {}
for nm, cols in FEATS.items():
    CONF[nm] = conf(y, cv_pred(X_of(cols), y))  # same seed/folds as r20_angles; perm p taken from r20_classifier.tsv
Rt = BAL[[f"R17A_{t}" for t in TFS]].values / BAL.total.values[:, None]; CONF["rule_R17A"] = conf(y, np.argmax(Rt / Rt.mean(0), 1))

# ================= B: motif-instance deviation =================
say("== B motif deviation")
pk_c, pk_s = Ac, Am
q = seqs(pk_c, pk_s - 250, pk_s + 250)
gc = np.array([(x.count("G") + x.count("C")) / max(len(x) - x.count("N"), 1) for x in q])
bw = pyBigWig.open(str(ATAC_BW))
atac = np.array([np.nan_to_num(bw.stats(ci, int(max(x - 250, 0)), int(x + 250), type="mean")[0] or 0) for ci, x in zip(pk_c, pk_s)])
fa = O13 / "r20_atac_peaks.fa"
with open(fa, "w") as fh:
    for i, x in enumerate(q):
        fh.write(f">{i}\n{x}\n")
MOT5 = [t for t in TFS if t in MOT]; ANN = np.zeros((len(pk_s), len(MOT5)), bool)
for j, t in enumerate(MOT5):
    out = subprocess.run(f"fimo --text --thresh 1e-5 --motif {MOT[t]} {MEME_DB} {fa}", shell=True, capture_output=True, text=True, executable="/bin/bash").stdout
    F = pd.read_csv(pd.io.common.StringIO(out), sep="\t"); ANN[F.sequence_name.astype(int).unique(), j] = True
say(f"ATAC peaks {len(pk_s)}; motif peaks {dict(zip(MOT5, ANN.sum(0)))}")
# counts per peak (+-250) for all 79 TFs, dedup reads
CNT = np.zeros((len(TF79), len(pk_s)), np.float32)
order = np.lexsort((pk_s, pk_c))
for k, t in enumerate(TF79):
    for ch in np.unique(pk_c):
        if ch in FIVE_DD[t]:
            m = np.flatnonzero(pk_c == ch); v = FIVE_DD[t][ch]
            CNT[k, m] = np.searchsorted(v, pk_s[m] + 250) - np.searchsorted(v, pk_s[m] - 250)
frac = CNT.sum(0) / CNT.sum(); Ntf = CNT.sum(1)
# matched background: 2-D quantile bins of GC x ATAC
gb = np.digitize(gc, np.quantile(gc, np.linspace(0, 1, 11)[1:-1])); ab = np.digitize(atac, np.quantile(atac, np.linspace(0, 1, 11)[1:-1]))
bins = gb * 10 + ab; members = {b: np.flatnonzero(bins == b) for b in np.unique(bins)}
NBG = 100


def bg_sets(ix):
    return np.stack([np.array([rng.choice(members[bins[i]]) for i in ix]) for _ in range(NBG)])


BG = {t: bg_sets(np.flatnonzero(ANN[:, j])) for j, t in enumerate(MOT5)}


def dev(obs_mat, ix):
    """obs_mat: n x peaks counts; ix: peak index array -> (sum obs - sum exp)/sum exp per row."""
    o = obs_mat[:, ix].sum(1); e = np.asarray(obs_mat.sum(1)).ravel() * frac[ix].sum(); return (np.asarray(o).ravel() - e) / np.maximum(e, 1e-9)


Z = np.zeros((len(TF79), len(MOT5)))
for j, t in enumerate(MOT5):
    ix = np.flatnonzero(ANN[:, j]); d0 = dev(CNT, ix); db = np.stack([dev(CNT, b) for b in BG[t]], 1)
    Z[:, j] = (d0 - db.mean(1)) / db.std(1)
ZD = pd.DataFrame(Z, TF79, [f"{t} motif" for t in MOT5]); ZD.to_csv(O13 / "r20_motifdev_z79.tsv", sep="\t", float_format="%.3f")
Z6 = ZD.loc[TFS]; say("pseudobulk deviation z (our TF x motif)\n" + Z6.round(2).to_string())
rk_col = {t: int(1 + (Z[:, j] > ZD.loc[t].values[j]).sum()) for j, t in enumerate(MOT5)}
rk_row = {t: int(1 + (Z6.loc[t].values > Z6.loc[t].values[j]).sum()) for j, t in enumerate(MOT5)}
M5 = Z6.loc[MOT5].values
say(f"own TF rank among 79 for its motif {rk_col}; own motif rank within our TF's row {rk_row}; 5x5 diag p {perm_p(M5, P5):.4f}")
# per cell (6 TFs)
pcell = []
for t in TFS:
    D = FR6[t]; cl = pd.Index(D.cell.unique()); ci = cl.get_indexer(D.cell)
    pi = np.full(len(D), -1)
    for ch in np.unique(pk_c):
        m = np.flatnonzero(D.c.values == ch); pm = np.flatnonzero(pk_c == ch)
        if not len(m) or not len(pm):
            continue
        o = np.argsort(pk_s[pm]); ps = pk_s[pm][o]; k = np.searchsorted(ps, D.p.values[m]); best = np.full(len(m), -1)
        for kk in (k - 1, k):
            kk2 = np.clip(kk, 0, len(ps) - 1); ok = np.abs(D.p.values[m] - ps[kk2]) <= 250; best = np.where((best < 0) & ok, pm[o][kk2], best)
        pi[m] = best
    ok = pi >= 0; X = sp.csr_matrix((np.ones(ok.sum()), (ci[ok], pi[ok])), shape=(len(cl), len(pk_s)))
    keep = np.asarray(X.sum(1)).ravel() >= 10; X = X[keep]
    for j, u in enumerate(MOT5):
        ix = np.flatnonzero(ANN[:, j]); d0 = dev(X, ix); db = np.stack([dev(X, b) for b in BG[u]], 1)
        zc = (d0 - db.mean(1)) / np.maximum(db.std(1), 1e-9)
        pcell.append(dict(TF=t, motif=u, cells=int(keep.sum()), mean_z=zc.mean(), ci_lo=zc.mean() - 1.96 * zc.std() / np.sqrt(len(zc)),
                          ci_hi=zc.mean() + 1.96 * zc.std() / np.sqrt(len(zc))))
PCZ = pd.DataFrame(pcell); PCZ.to_csv(O13 / "r20_motifdev_percell.tsv", sep="\t", index=False, float_format="%.4f")
say("per-cell mean deviation z (cells with >=10 reads in ATAC peaks)\n" + PCZ.pivot(index="TF", columns="motif", values="mean_z").loc[TFS].round(3).to_string())
(O13 / "r20b_log.txt").write_text("\n".join(LOG))

# ================= renders =================
fig, ax = plt.subplots(1, 4, figsize=(17, 4.3))
for a, nm in zip(ax, ["chip_sets", "control_sets", "depth_only", "rule_R17A"]):
    im = a.imshow(CONF[nm], cmap="Reds", vmin=0, vmax=max(.5, CONF[nm].max())); a.set_xticks(range(6)); a.set_xticklabels(TFS, rotation=45, fontsize=7)
    a.set_yticks(range(6)); a.set_yticklabels(TFS, fontsize=7); r_ = CL.set_index("features").loc[nm]
    a.set_title(f"{nm}\nbalanced acc {r_.balanced_acc:.2f}" + (f", perm p {r_.null_p:.3f}" if nm != "rule_R17A" else "") + " (chance .17)", fontsize=8)
    for i in range(6):
        for j in range(6):
            a.text(j, i, f"{CONF[nm][i, j]:.2f}", ha="center", va="center", fontsize=6)
    a.set_xlabel("predicted"); a.set_ylabel("true TF")
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r20_classifier.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.4]})
v = np.nanmax(np.abs(Z6.values)); ax[0].imshow(Z6.values, cmap="RdBu_r", vmin=-v, vmax=v)
ax[0].set_xticks(range(len(MOT5))); ax[0].set_xticklabels(Z6.columns, rotation=45, fontsize=8); ax[0].set_yticks(range(6)); ax[0].set_yticklabels([f"ours {t}" for t in TFS], fontsize=8)
for i in range(6):
    for j in range(len(MOT5)):
        ax[0].text(j, i, f"{Z6.values[i, j]:.1f}", ha="center", va="center", fontsize=7, fontweight="bold" if TFS[i] == MOT5[j] else "normal")
ax[0].set_title(f"pseudobulk motif deviation z vs matched background\nown TF rank among 79: {rk_col}", fontsize=8)
for j, u in enumerate(MOT5):
    zs = np.sort(Z[:, j]); ax[1].scatter(np.full(len(Z), j) + rng.uniform(-.25, .25, len(Z)), Z[:, j], s=6, color="#999999")
    for i, t in enumerate(TFS):
        ax[1].scatter(j, ZD.loc[t].values[j], s=30 if t == u else 14, color="#b2182b" if t == u else "#2166ac", zorder=3)
ax[1].set_xticks(range(len(MOT5))); ax[1].set_xticklabels([f"{u} motif" for u in MOT5], fontsize=8); ax[1].set_ylabel("deviation z")
ax[1].set_title("all 79 TFs (grey), our 6 (blue), own TF (red)", fontsize=8)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r20_motifdev.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

fig, ax = plt.subplots(1, len(MOT5), figsize=(15, 3.6), sharey=False)
for j, u in enumerate(MOT5):
    d = PCZ[PCZ.motif == u].set_index("TF").loc[TFS]
    ax[j].errorbar(range(6), d.mean_z, yerr=[d.mean_z - d.ci_lo, d.ci_hi - d.mean_z], fmt="o", color="#444444")
    ax[j].scatter([TFS.index(u)], [d.loc[u, "mean_z"]], color="#b2182b", zorder=3); ax[j].axhline(0, color="k", lw=.5)
    ax[j].set_xticks(range(6)); ax[j].set_xticklabels(TFS, rotation=45, fontsize=7); ax[j].set_title(f"{u} motif, per-cell z (mean, 95% CI)", fontsize=8)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r20_motifdev_percell.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for a, V in zip(ax, ("17A", "14A")):
    d = DD[DD.rows == V].set_index("reads"); x = np.arange(6)
    a.bar(x - .2, [d.loc["raw", f"first_{t}"] for t in TFS], .4, label=f"raw (p {d.loc['raw', 'p6']:.3f})", color="#999999")
    a.bar(x + .2, [d.loc["dedup", f"first_{t}"] for t in TFS], .4, label=f"dedup (p {d.loc['dedup', 'p6']:.3f})", color="#b2182b")
    a.set_xticks(x); a.set_xticklabels([f"{t}\ndup {DR.set_index('TF').loc[t, 'dup_rate']:.1%}" for t in TFS], fontsize=7)
    a.set_ylabel("own block first (bootstrap)"); a.set_title(f"{V} rows", fontsize=9); a.legend(fontsize=7)
fig.tight_layout(); [fig.savefig(FIG / f"fig2_r20_dedup.{e}", dpi=200) for e in ("png", "pdf")]; plt.close(fig)
say("done")
