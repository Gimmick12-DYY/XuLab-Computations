#!/usr/bin/env python
"""Round 14 (round13/SPEC14.md): variants A distal, B motif-anchored, C high-quality cells, D TF/pool ratio on the
round 11 ChIP-differential peaks. Writes source_data/tornado14_{A,B,C,D}.npz and OUT/round13/r14_*.tsv."""
import gzip
import subprocess
from itertools import permutations

import numpy as np
import pandas as pd
import pyBigWig
from scipy.ndimage import gaussian_filter1d

from r13_common import INP, LAB, O13, OUT, SD, TFS, chip_prof, imp_prof, sh, table
from fig2_common import FASTA, GTF, MEME_DB

pd.set_option("display.width", 250)
O11 = OUT / "round11_chipdeseq2"; BW = OUT / "round6_diffpeaks/heatmaps/bw"
Rg = pd.read_csv(O11 / "regions.tsv", sep="\t")
D = {t: pd.read_csv(O11 / f"deseq2_{t}.tsv.gz", sep="\t") for t in TFS}
MOT = {"CTCF": "CTCF_HUMAN.H11MO.0.A", "MAZ": "MAZ_HUMAN.H11MO.0.A", "ZBTB7A": "ZBT7A_HUMAN.H11MO.0.A",
       "ZIC2": "ZIC2_HUMAN.H11MO.0.D", "ZNF282": "ZN282_HUMAN.H11MO.0.D"}
FIVE = sorted(p.stem for p in (INP / "five").glob("*.npz"))
EDG = np.arange(-2000, 2001, 50); CTR, FL = slice(38, 42), np.r_[0:20, 60:80]; PF_FL = np.r_[0:10, 70:80]
FRAG = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.{t}.bed.gz"

tss = O13 / "r14_tss.bed"
if not tss.exists():
    rows = []
    with gzip.open(GTF, "rt") as fh:
        for l in fh:
            if not l.startswith("#"):
                p = l.split("\t", 8)
                if p[2] == "transcript":
                    x = int(p[3]) - 1 if p[6] == "+" else int(p[4]) - 1; rows.append((p[0], x, x + 1))
    pd.DataFrame(rows).drop_duplicates().sort_values([0, 1]).to_csv(tss, sep="\t", header=False, index=False)


def seqs(c, a, b):
    tmp = O13 / "r14_tmp.bed"; pd.DataFrame({0: c, 1: np.maximum(a, 0), 2: b, 3: [f"s{i}" for i in range(len(c))]}).to_csv(tmp, sep="\t", header=False, index=False)
    out = sh(f"bedtools getfasta -name -fi {FASTA} -bed {tmp}").split(">")[1:]
    return [x.split("\n", 1)[1].replace("\n", "").upper() for x in out]


def cpg_like(c, s):
    r = []
    for q in seqs(c, s - 250, s + 250):
        n = max(len(q), 1); g, cc, cg = q.count("G"), q.count("C"), q.count("CG")
        r.append((g + cc) / n >= 0.5 and (cg * n / max(g * cc, 1)) >= 0.6)
    return np.array(r, bool)


def distal_rows(t, cut=0.05):
    d = np.flatnonzero((np.nan_to_num(D[t].padj.values, nan=1) < cut) & (D[t].lfc.values > 1) & (Rg[f"summit_{t}"].values >= 0))
    c, s = Rg.chrom.values[d], Rg[f"summit_{t}"].values[d].astype(np.int64)
    tmp = O13 / "r14_tmp2.bed"; pd.DataFrame({0: c, 1: s, 2: s + 1, 3: np.arange(len(s))}).to_csv(tmp, sep="\t", header=False, index=False)
    near = np.zeros(len(s), bool); near[[int(l.split("\t")[3]) for l in sh(f"bedtools window -u -w 1000 -a {tmp} -b {tss}").splitlines()]] = True
    keep = ~near; keep[keep] = ~cpg_like(c[keep], s[keep])
    print(f"  {t}: diff {len(d)}, near TSS {near.sum()}, CpG-like (non-TSS) {(~near).sum() - keep.sum()}, distal {keep.sum()}", flush=True)
    d, c, s = d[keep], c[keep], s[keep]; o = np.argsort(-D[t].lfc.values[d], kind="stable")
    return c[o], s[o]


def motif_centre(t, c, s):
    if t not in MOT:
        return np.zeros(0, int), np.zeros(0, np.int64)
    fa = O13 / f"r14_{t}.fa"
    with open(fa, "w") as fh:
        for i, q in enumerate(seqs(c, s - 100, s + 100)):
            fh.write(f">{i}\n{q}\n")
    out = subprocess.run(f"fimo --text --thresh 1e-4 --motif {MOT[t]} {MEME_DB} {fa}", shell=True,
                         capture_output=True, text=True, executable="/bin/bash").stdout
    F = pd.read_csv(pd.io.common.StringIO(out), sep="\t")
    F = F.sort_values("p-value").drop_duplicates("sequence_name")
    i = F.sequence_name.astype(int).values; cen = s[i] - 100 + ((F.start.values + F.stop.values) // 2) - 1
    o = np.argsort(i); return i[o], cen[o]


def sort_own(t, c, s):
    bw = pyBigWig.open(str(BW / f"{t}.bw"))
    own = np.array([np.nan_to_num(bw.stats(ci, int(x - 250), int(x + 250), type="mean")[0] or 0) for ci, x in zip(c, s)])
    return np.argsort(-own, kind="stable")


def hist(q, c, s):
    out = np.zeros((len(s), len(EDG) - 1), np.float32)
    for ch in np.unique(c):
        if ch in q:
            v = q[ch]; m = np.flatnonzero(c == ch); lo = np.searchsorted(v, s[m] - 2000); hi = np.searchsorted(v, s[m] + 2000)
            for r, a, e in zip(m, lo, hi):
                out[r] = np.histogram(v[a:e] - s[r], EDG)[0]
    return out


def all_counts(c, s):
    C, T = {}, {}
    for t in FIVE:
        z = np.load(INP / "five" / f"{t}.npz"); C[t] = hist(z, c, s); T[t] = sum(len(z[k]) for k in z.files)
    return C, T


def hq_five():
    """top 25% cells per TF by FRiP on own MACS2 peaks outside the ChIP region union -> {TF: {chrom: sorted 5' ends}}, report"""
    reg = O13 / "r14_chipunion.bed"; Rg[["chrom", "start", "end"]].to_csv(reg, sep="\t", header=False, index=False)
    out, rep = {}, []
    for t in TFS:
        pk = O13 / f"r14_{t}_ownpk.bed"
        L = pd.read_csv(LAB.format(t=t), sep="\t", header=None, usecols=range(9)); L = L[L[8] >= 1.30103][[0, 1, 2]].sort_values([0, 1])
        L.to_csv(pk, sep="\t", header=False, index=False)
        P = pd.read_csv(pd.io.common.StringIO(sh(f"bedtools intersect -v -a {pk} -b {reg} | bedtools merge -i -")), sep="\t", header=None)
        B = pd.read_csv(FRAG.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "a", "b", "cell", "st"])
        B["p"] = B.a  # + strand start = 5' end; - strand records are 1 bp at the 5' end
        inpk = np.zeros(len(B), bool)
        for ch, g in B.groupby("c"):
            pp = P[P[0] == ch]
            if len(pp):
                k = np.searchsorted(pp[1].values, g.p.values, side="right") - 1
                inpk[g.index.values] = (k >= 0) & (g.p.values < pp[2].values[np.clip(k, 0, None)])
        cs = pd.DataFrame({"cell": B.cell, "in": inpk}).groupby("cell")["in"].agg(["sum", "size"])
        el = cs[cs["size"] >= 10]; fr = el["sum"] / el["size"]; top = fr[fr >= fr.quantile(0.75)].index
        Bk = B[B.cell.isin(top)]
        out[t] = {ch: np.sort(g.p.values) for ch, g in Bk.groupby("c")}
        rep.append(dict(TF=t, cells_total=len(cs), cells_ge10=len(el), cells_kept=len(top), reads_total=len(B), reads_kept=len(Bk),
                        frip_all=float(cs["sum"].sum() / cs["size"].sum()), frip_kept=float(Bk.shape[0] and inpk[Bk.index].mean())))
    R = pd.DataFrame(rep); R.to_csv(O13 / "r14C_cells.tsv", sep="\t", index=False); print(R.to_string(), flush=True)
    return out


def perm(M):
    def st(A):
        n = len(A); return np.trace(A) / n - (A.sum() - np.trace(A)) / (n * n - n)
    o = st(M); nul = np.array([st(M[:, list(p)]) for p in permutations(range(len(M)))])
    return o, float(np.mean(nul >= o - 1e-12))


def lr(P, m, ctr=CTR, fl=FL):
    return np.log2(max(P[m][:, ctr].mean(), 1e-9) / max(P[m][:, fl].mean(), 1e-9))


def evaluate(V, c, s, blk, raw, rawcnt, pool, poolcnt, tfs_eval):
    nb = np.bincount(blk, minlength=6); ev = [TFS.index(t) for t in tfs_eval]
    PF = np.array([[lr(raw[i], blk == b, CTR, PF_FL) if nb[b] else np.nan for b in range(6)] for i in range(6)])
    SC = np.array([[lr(raw[i], blk == b) - lr(pool[i], blk == b) if nb[b] else np.nan for b in range(6)] for i in range(6)])
    PF = 2 ** PF
    bulk = np.zeros((0, 6)); ours = np.zeros((0, 6))
    bws = [pyBigWig.open(str(BW / f"{t}.bw")) for t in TFS]
    chipc = np.stack([[np.nan_to_num(bw.stats(ci, int(x - 100), int(x + 100), type="mean")[0] or 0) for ci, x in zip(c, s)] for bw in bws], 1)
    for b in ev:
        idx = np.flatnonzero(blk == b)
        for g in np.array_split(idx, 30):
            if not len(g):
                continue
            bulk = np.vstack([bulk, np.log2(chipc[g].mean(0) + 0.01)])
            f = lambda X: np.log2((X[g][:, CTR].sum() + .5) / (X[g][:, FL].sum() + .5))
            ours = np.vstack([ours, [f(rawcnt[i]) - f(poolcnt[i]) for i in range(6)]])
    SG = np.array([[np.corrcoef(bulk[:, i], ours[:, j])[0, 1] for j in range(6)] for i in range(6)])
    lines = [f"[{V}] n per block {dict(zip(TFS, nb))}"]
    for nm, M, rl, cl in (("peakflank", PF, [f"{t} (ours)" for t in TFS], [f"{t} block" for t in TFS]),
                          ("poolscore", SC, [f"{t} (ours)" for t in TFS], [f"{t} block" for t in TFS]),
                          ("summitgroup_r", SG, [f"{t} ChIP" for t in TFS], [f"{t} (ours)" for t in TFS])):
        T = table(M, rl, cl); T.to_csv(O13 / f"r14{V}_{nm}.tsv", sep="\t", float_format="%.3f")
        Me = M[np.ix_(ev, ev)]; o, p = perm(Me); ev5 = [k for k in range(len(ev)) if tfs_eval[k] != "CTCF"]; o5, p5 = perm(Me[np.ix_(ev5, ev5)])
        rk = {tfs_eval[k]: int(1 + (Me[k] > Me[k, k]).sum()) for k in range(len(ev))}
        lines.append(f"{nm}\n{T.round(3).to_string()}\nown rank {rk}; diag-off {o:.3f} p={p:.4f} ({len(ev)} TFs) | no CTCF {o5:.3f} p={p5:.3f}")
    txt = "\n".join(lines); print(txt, flush=True); (O13 / f"r14{V}_summary.txt").write_text(txt)


if __name__ == "__main__":
    # ---- rows ----
    print("A distal rows", flush=True)
    rowsA, rowsB = [], []
    for b, t in enumerate(TFS):
        c, s = distal_rows(t)
        ca, sa = c[:1000], s[:1000]; o = sort_own(t, ca, sa); rowsA.append(pd.DataFrame({"block": b, "chrom": ca[o], "summit": sa[o]}))
        i, cen = motif_centre(t, c, s)
        print(f"  {t}: motif hits {len(i)} of {len(s)} distal" if t in MOT else f"  {t}: no HOCOMOCO v11 motif, block skipped", flush=True)
        i, cen = i[:1000], cen[:1000]; cb = c[i]
        if len(i):
            o = sort_own(t, cb, cen); rowsB.append(pd.DataFrame({"block": b, "chrom": cb[o], "summit": cen[o]}))
    hq = hq_five()
    for V, R in (("A", pd.concat(rowsA, ignore_index=True)), ("B", pd.concat(rowsB, ignore_index=True))):
        c, s, blk = R.chrom.values, R.summit.values.astype(np.int64), R.block.values.astype(int)
        C, T = all_counts(c, s); sc_ = sum(C.values()); st_ = sum(T.values())
        rawcnt = np.stack([C[t] for t in TFS]); raw = np.stack([C[t] * 1e6 / T[t] for t in TFS])
        poolcnt = np.stack([sc_ - C[t] for t in TFS]); pool = np.stack([(sc_ - C[t]) * 1e6 / (st_ - T[t]) for t in TFS])
        chip = chip_prof(c, s, 2000, 50)
        evaluate(V, c, s, blk, raw, rawcnt, pool, poolcnt, TFS if V == "A" else list(MOT))
        nb = np.bincount(blk, minlength=6); bn = np.array([f"{t} ChIP-diff. distal" + (" + motif" if V == "B" else "") for t in TFS])
        extra = {}
        if V == "A":
            extra["imp"] = imp_prof(c, s, 10)
            I = extra["imp"]; Mi = np.array([[np.nanmean(np.nanmean(I[i, blk == b], 0)[[10]]) / max(np.nanmean(np.nanmean(I[i, blk == b], 0)[np.r_[0:3, 18:21]]), 1e-9) for b in range(6)] for i in range(6)])
            Ti = table(Mi, [f"{t} (ours imputed)" for t in TFS], [f"{t} block" for t in TFS]); Ti.to_csv(O13 / "r14A_imputed_peakflank.tsv", sep="\t", float_format="%.3f")
            print("A imputed peak/flank\n", Ti.round(2).to_string(), "\nown rank", {t: int(1 + (Mi[i] > Mi[i, i]).sum()) for i, t in enumerate(TFS)}, flush=True)
            # C: high-quality cells, same rows
            hc = np.stack([hist(hq[t], c, s) for t in TFS]); ht = np.array([sum(len(v) for v in hq[t].values()) for t in TFS], float)
            hraw = hc * (1e6 / ht)[:, None, None]
            evaluate("C", c, s, blk, hraw, hc, pool, poolcnt, TFS)
            np.savez_compressed(SD / "tornado14_C.npz", tfs=np.array(TFS), block=blk, block_names=np.array([f"{t} ChIP-diff. distal" for t in TFS]),
                                block_n=nb, chip=chip, ours=hraw.astype(np.float32), mode="cpm", ours_label="ours, top-25% cells")
            # D: ratio
            g = lambda X: gaussian_filter1d(X.astype(float), 2, axis=2)
            rs, ps = g(raw), g(pool); eps = ps[:, :, FL].mean(axis=(1, 2))[:, None, None]
            ratio = np.log2((rs + eps) / (ps + eps))
            evaluate("D", c, s, blk, raw, rawcnt, pool, poolcnt, TFS)
            np.savez_compressed(SD / "tornado14_D.npz", tfs=np.array(TFS), block=blk, block_names=np.array([f"{t} ChIP-diff. distal" for t in TFS]),
                                block_n=nb, chip=chip, ours=ratio.astype(np.float32), mode="ratio", ours_label="log2 ours / pool")
        np.savez_compressed(SD / f"tornado14_{V}.npz", tfs=np.array(TFS), block=blk, block_names=bn, block_n=nb, chip=chip,
                            ours=raw.astype(np.float32), mode="cpm", ours_label="ours (raw)", **extra)
    print("done")
