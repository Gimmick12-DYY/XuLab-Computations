#!/usr/bin/env python
"""Round 25 (round13/SPEC25.md B): opposite direction, sites from OUR IMPUTED data only, genome-wide 1 kb bins; does bulk ChIP fit?"""
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp

import r24e_tornado as E
from fig2_common import ATAC_UNION, BLACKLIST, bin_index
from r13_common import PEAKS, imp_setup
from r14_variants import FL, INP, TFS

E.PREFIX = "fig2_tornado_r25_"; E.CTR = slice(30, 50)   # centre = the whole 1 kb bin, flank = 1-2 kb
CH = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
I = imp_setup(); off, N, fmask = I["off"], I["N"], I["fmask"]; M = sp.load_npz(INP / "imp79_mdrop5.npz").tocsr()
chrom = np.empty(N, object); pos = np.zeros(N, np.int64)
for c, (o, n) in off.items():
    chrom[o:o + n] = c; pos[o:o + n] = np.arange(n) * 1000
B = pd.DataFrame({"chrom": chrom, "start": pos, "end": pos + 1000, "bin": np.arange(N)})[fmask & np.isin(chrom, CH)]
f = E.bed(B, "r25_bins.bed")


def hit(path):
    r = np.zeros(N, bool); x = E.sh(f"bedtools intersect -u -a {f} -b {path} | cut -f4").split(); r[np.array(x, int)] = True; return r


bins = B.bin.values; bins = bins[~hit(BLACKLIST)[bins]]
A = np.stack([M[k].toarray().ravel()[bins] / I["ncell"][k] for k in range(len(I["tf79"]))]); pool = A.mean(0)
V = A[[I["tf79"].index(t) for t in TFS]]; Vn = V / V.mean(1, keepdims=True)
S = np.stack([np.log2((Vn[i] + .05) / (np.delete(Vn, i, 0).mean(0) + .05)) for i in range(6)]); own = S.argmax(0); best = S.max(0)
E.say(f"imputed bins in the Mdrop5 mask, blacklist removed: {len(bins)}")
E.say("bins per TF by score (exclusive, highest score)\n" + pd.DataFrame({f">{m}": [int(((own == i) & (best > m)).sum()) for i in range(6)] for m in (0, .5, 1, 2)}, index=TFS).to_string())
PK = np.stack([hit(PEAKS[t])[bins] for t in TFS]); atac = hit(ATAC_UNION)[bins]
q = np.searchsorted(np.quantile(pool, np.linspace(0, 1, 51)[1:-1]), pool)
base = np.stack([np.bincount(q, PK[i], 50) / np.bincount(q, minlength=50) for i in range(6)])   # ChIP-peak rate per pooled-signal bin
z = lambda X: (X - X.mean(1, keepdims=True)) / X.std(1, keepdims=True)
SUB, summ, ov = {}, [], []
SIG = "signal" in sys.argv[1:]; TAG = "_signal" if SIG else ""   # signal: bin must be in the top 5% of its TF's own imputed signal, ties random
strong = np.stack([V[i] >= np.quantile(V[i], .95) for i in range(6)]) if SIG else np.ones(V.shape, bool); tie = np.random.default_rng(2525).random(len(bins))


def fit(name):
    def sub(CI, blk):
        d = np.stack([np.nanmean(CI[i][:, E.CTR], 1) - np.nanmean(CI[i][:, FL], 1) for i in range(6)]); idx = [np.flatnonzero(blk == b) for b in range(6)]
        Mx = np.array([[d[i, x].mean() for x in idx] for i in range(6)]); r = np.random.default_rng(2525); fst = np.zeros(6)
        for _ in range(1000):
            T = np.array([d[:, r.choice(x, len(x))].mean(1) for x in idx]).T; fst += T.argmax(1) == np.arange(6)
        a, nc = list(range(6)), list(range(1, 6)); SUB[name] = dict(zip(TFS, fst / 1000))
        ps = [E.chip_p(Mx, a), E.chip_p(Mx, nc), E.chip_p(z(Mx), a), E.chip_p(z(Mx), nc)]
        E.say(f"[{name}] BULK CHIP FIT own-first {SUB[name]}; own rank {dict(zip(TFS, [int(1 + (Mx[i] > Mx[i, i]).sum()) for i in a]))}; "
              f"diagonal p {ps[0]:.4f}, no CTCF {ps[1]:.4f}; each ChIP z-scored over blocks p {ps[2]:.4f}, no CTCF {ps[3]:.4f}")
        return ("bulk ChIP fit: own-first " + ", ".join(f"{t} {v:.2f}" for t, v in SUB[name].items()) + f"; p {ps[0]:.3f}, no CTCF {ps[1]:.3f}"
                "  (our raw / imputed columns are high by selection)")
    return sub


for n, name in ((500, f"imputeddiff_genome{TAG}"), (1000, f"imputeddiff_genome{TAG}_top1000")):
    rows = []; ob, en = np.zeros((6, 6)), np.zeros((6, 6))
    for b, t in enumerate(TFS):
        k = np.flatnonzero((own == b) & (best > 0) & strong[b]); k = k[np.lexsort((tie[k], -best[k]))][:n]
        ob[:, b] = PK[:, k].mean(1); en[:, b] = ob[:, b] / np.maximum(base[:, q[k]].mean(1), 1e-9)
        rows.append(pd.DataFrame({"block": b, "chrom": chrom[bins[k]], "summit": pos[bins[k]] + 500, "region": bins[k], "padj": np.nan, "lfc": best[k]}))
        ov.append(dict(rows=name, TF=t, n=len(k), min_log2=best[k].min(), median_log2=np.median(best[k]), median_frac_cells=np.median(V[b, k]),
                       genome_median_frac_cells=np.median(V[b]), loci_5kb=int(1 + (np.diff(np.sort(bins[k])) > 5).sum()), pct_ATAC=100 * atac[k].mean(), top_chrom=pd.Series(chrom[bins[k]]).value_counts().head(2).to_dict()))
    bl = [f"{t} bins" for t in TFS]
    E.say(f"[{name}] % of bins with a bulk ChIP peak (rows = ChIP)\n" + pd.DataFrame(100 * ob, TFS, bl).round(1).to_string()
          + "\nsame, fold over mask bins of equal 79-TF imputed signal\n" + pd.DataFrame(en, TFS, bl).round(2).to_string()
          + f"\nown rank by fold {dict(zip(TFS, [int(1 + (en[i] > en[i, i]).sum()) for i in range(6)]))}; diagonal p on log2 fold {E.chip_p(np.log2(en + .05), list(range(6))):.4f}, no CTCF {E.chip_p(np.log2(en + .05), list(range(1, 6))):.4f}")
    rows.append(E.CTRL)
    E.run(name, pd.concat(rows, ignore_index=True), f"Round 25: top {n} genome-wide 1 kb bins per TF from our IMPUTED data only (TF vs mean of other 5{', bins in the top 5% of that TF signal' if SIG else ''})", True, summ, fit(name))
E.say(pd.DataFrame(ov).round(3).to_string(index=False)); pd.DataFrame(ov).to_csv(E.O24 / f"r25_sites{TAG}.tsv", sep="\t", index=False)
X = pd.DataFrame(summ); X["chip_own_first"] = [SUB[r][t] for r, t in zip(X.rows, X.TF)]; X.to_csv(E.O24 / f"r25_summary{TAG}.tsv", sep="\t", index=False, float_format="%.4f")
(E.O24 / f"r25_log{TAG}.txt").write_text("\n".join(E.LOG)); E.say("done")
