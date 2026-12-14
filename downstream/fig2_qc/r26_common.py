"""Round 26 shared: round 11 sites and per-site centre/flank read and cell counts from the barcoded fragment files."""
import numpy as np
import pandas as pd

from r11_common import O11
from r14_variants import TFS

FR = "/vast/som/xujie_lab/TAGATG-293T/bigwig/fragment/TF.{t}.bed.gz"


def sites(top=None):
    Rg = pd.read_csv(O11 / "regions.tsv", sep="\t"); rows = []
    for b, t in enumerate(TFS):
        d = pd.read_csv(O11 / f"deseq2_{t}.tsv.gz", sep="\t")
        k = np.flatnonzero((np.nan_to_num(d.padj.values, nan=1) < .05) & (d.lfc.values > 1) & (Rg[f"summit_{t}"].values >= 0))
        k = k[np.argsort(-d.lfc.values[k], kind="stable")][:top]
        rows.append(pd.DataFrame({"block": b, "chrom": Rg.chrom.values[k], "summit": Rg[f"summit_{t}"].values[k].astype(np.int64), "region": Rg.id.values[k], "padj": d.padj.values[k], "lfc": d.lfc.values[k]}))
    return pd.concat(rows, ignore_index=True)


def load(t):
    d = pd.read_csv(FR.format(t=t), sep="\t", header=None, usecols=[0, 1, 2, 3, 5], names=["c", "s", "e", "bc", "st"]).query("c != 'chrM'")   # five/*.npz has no chrM
    d["p"] = np.where(d.st.values == "+", d.s.values, d.e.values - 1); d["cell"] = pd.factorize(d.bc)[0]
    return {c: (x.p.values, x.cell.values) for c, x in d.sort_values("p").groupby("c")}, np.bincount(d.cell.values)


def pairs(F, c, s, W=2000):
    """(row, cell, distance) of every read within +-W of every row."""
    r_, c_, d_ = [], [], []
    for ch in np.unique(c):
        if ch not in F:
            continue
        p, cell = F[ch]; m = np.flatnonzero(c == ch); lo, hi = np.searchsorted(p, s[m] - W), np.searchsorted(p, s[m] + W); n = hi - lo
        ix = np.repeat(lo - np.r_[0, np.cumsum(n)[:-1]], n) + np.arange(n.sum()); rr = np.repeat(m, n)
        r_.append(rr); c_.append(cell[ix]); d_.append(p[ix] - s[rr])
    return np.concatenate(r_), np.concatenate(c_), np.concatenate(d_)


def cf(r, cell, d, n, once):
    """centre and flank counts per row; once = each cell once per row and zone."""
    out = []
    for m in (np.abs(d + .5) < 100, np.abs(d + .5) > 1000):
        x = r[m] * 10_000_000 + cell[m]; x = np.unique(x) if once else x; out.append(np.bincount(x // 10_000_000, minlength=n))
    return out
