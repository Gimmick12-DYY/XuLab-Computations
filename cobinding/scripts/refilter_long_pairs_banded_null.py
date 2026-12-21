#!/usr/bin/env python3
"""Refilter round-2 (5 Mb) Cicero pairs with a distance-banded shuffle null.

The round-2 Cicero run is repeated on peak-shuffled counts (03_run_cicero.R
--shuffle perm). A Gaussian (mean, SD) is fitted to the shuffled coaccess in
each distance band, and every real round-2 pair gets p = 1 - Phi((coaccess - mu_band) / sd_band),
the same one-sided test as cicero_conns_to_edges.py --pval-method shuffle.
Pairs with p <= --max-p are kept; BH q is computed across all unique real pairs.
Writes peak_edges.tsv (all kept), peak_edges.long.tsv (> --min-span) and
peak_edges.combined.tsv (1 Mb pairs + long), plus band_null.tsv.
"""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

BANDS = [0, 250_000, 500_000, 1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_001]


def to_colon(p: str) -> str:
    c, s, e = p.split("_")
    return f"{c}:{s}-{e}"


def mids(a: pd.Series, b: pd.Series) -> np.ndarray:
    ma = a.str.split("_", expand=True)
    mb = b.str.split("_", expand=True)
    m1 = (ma[1].astype(np.int64) + ma[2].astype(np.int64)) // 2
    m2 = (mb[1].astype(np.int64) + mb[2].astype(np.int64)) // 2
    return np.abs(m2.values - m1.values)


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t")
    d = d[d.Peak1 != d.Peak2].dropna(subset=["coaccess"])
    d["c1"] = d.Peak1.str.split("_").str[0]
    d["c2"] = d.Peak2.str.split("_").str[0]
    d = d[d.c1 == d.c2].copy()
    a = np.where(d.Peak1 < d.Peak2, d.Peak1, d.Peak2)
    b = np.where(d.Peak1 < d.Peak2, d.Peak2, d.Peak1)
    d["Peak1"], d["Peak2"] = a, b
    d = d.groupby(["Peak1", "Peak2"], as_index=False)["coaccess"].max()
    d["span"] = mids(d.Peak1, d.Peak2)
    d["band"] = np.digitize(d.span, BANDS) - 1
    return d


def bh(p: np.ndarray) -> np.ndarray:
    n = len(p)
    o = np.argsort(p)
    q = p[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real", type=Path, required=True)
    ap.add_argument("--shuf", type=Path, required=True)
    ap.add_argument("--round2-edges", type=Path, required=True, help="old round-2 peak_edges.tsv (column template + annotations)")
    ap.add_argument("--one-mb-edges", type=Path, required=True)
    ap.add_argument("--max-p", type=float, default=0.05)
    ap.add_argument("--min-span", type=int, default=1_000_000)
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)

    real, shuf = load(a.real), load(a.shuf)
    rows = []
    mu = np.full(len(BANDS) - 1, np.nan)
    sd = np.full(len(BANDS) - 1, np.nan)
    for i in range(len(BANDS) - 1):
        x = shuf.coaccess[shuf.band == i].values
        if len(x) > 1:
            mu[i], sd[i] = x.mean(), x.std()
        r = real.coaccess[real.band == i].values
        rows.append({"band_lo": BANDS[i], "band_hi": BANDS[i + 1] - (1 if i == len(BANDS) - 2 else 0),
                     "n_shuf": len(x), "mu_shuf": mu[i], "sd_shuf": sd[i],
                     "shuf_p95": np.quantile(x, 0.95) if len(x) else np.nan,
                     "n_real": len(r), "real_median": np.median(r) if len(r) else np.nan})
    real["pval"] = norm.sf((real.coaccess.values - mu[real.band]) / sd[real.band])
    real["qval"] = bh(real.pval.values)
    # empirical per-band p (fraction of shuffled pairs >= coaccess), reported alongside
    emp = np.ones(len(real))
    for i in range(len(BANDS) - 1):
        x = np.sort(shuf.coaccess[shuf.band == i].values)
        m = (real.band == i).values
        if len(x):
            emp[m] = (len(x) - np.searchsorted(x, real.coaccess.values[m], side="left") + 1) / (len(x) + 1)
    real["emp_p"] = emp
    keep = real[real.pval <= a.max_p].copy()
    for row in rows:
        m = (keep.span >= row["band_lo"]) & (keep.span < row["band_hi"] + 1)
        row["n_real_kept"] = int(m.sum())
        me = (real.span >= row["band_lo"]) & (real.span < row["band_hi"] + 1)
        row["n_real_kept_empirical"] = int(((real.emp_p <= a.max_p) & me).sum())
    bt = pd.DataFrame(rows)
    bt.to_csv(a.out_dir / "band_null.tsv", sep="\t", index=False)
    print(bt.to_string(index=False))

    old = pd.read_csv(a.round2_edges, sep="\t")
    cols = list(old.columns)
    old_ann = old.set_index(["peak1", "peak2"])
    keep["peak1"] = keep.Peak1.map(to_colon)
    keep["peak2"] = keep.Peak2.map(to_colon)
    # type/n_links annotations: take from the old round-2 table when the pair is there,
    # otherwise mark unknown (cluster_peaks only uses peak1/peak2/coaccess/qval).
    extra = [c for c in cols if c not in ("peak1", "peak2", "coaccess", "pval", "qval")]
    for c in extra:
        keep[c] = [old_ann[c].get((p1, p2), np.nan) if (p1, p2) in old_ann.index else np.nan
                   for p1, p2 in zip(keep.peak1, keep.peak2)]
    out = keep[cols]
    out.to_csv(a.out_dir / "RBBP4.peak_edges.tsv", sep="\t", index=False)
    long = out[keep.span.values > a.min_span]
    long.to_csv(a.out_dir / "RBBP4.peak_edges.long.tsv", sep="\t", index=False)
    one = pd.read_csv(a.one_mb_edges, sep="\t")
    if list(one.columns) != cols:
        raise SystemExit("1 Mb and round-2 edge files have different columns")
    pd.concat([one, long]).to_csv(a.out_dir / "RBBP4.peak_edges.combined.tsv", sep="\t", index=False)
    n_old_long = int((mids(old.peak1.str.replace(":", "_").str.replace("-", "_"),
                           old.peak2.str.replace(":", "_").str.replace("-", "_")) > a.min_span).sum())
    print(f"real unique pairs {len(real):,}; kept p<={a.max_p}: {len(out):,}")
    print(f"long-range (> {a.min_span:,}) pairs: banded null {len(long):,} vs old single null {n_old_long:,}")
    print(f"combined {len(one) + len(long):,}")
    print(f"long-range kept with the empirical per-band null instead: "
          f"{int(((real.emp_p <= a.max_p) & (real.span > a.min_span)).sum()):,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
