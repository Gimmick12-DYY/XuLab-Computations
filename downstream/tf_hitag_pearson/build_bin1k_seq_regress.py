#!/usr/bin/env python3
"""Regress promoter proximity, CpG density and GC content (plus OmniATAC) out of every 1 kb track.

Covariates per 1 kb bin (cached under bin1k/columns/covariates/):
  log10 distance to the nearest TSS (ENCODE gene TSS set ENCFF766FGL), CpG count,
  GC fraction, from hg38.fa. Model per track: cubic in each covariate, then (second model) the
  same plus the cubic in log OmniATAC from build_bin1k_atac_regress.py.
Same log scale and metrics as build_bin1k_atac_regress.py.

Outputs: downstream/tf_hitag_pearson/bin1k_seq_regress/
"""
from __future__ import annotations

import gzip
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from build_bin1k_correlations import COL, REGIONS, load_regions, write_tsv
from build_bin1k_atac_regress import atac_column, cross, heat, load, logscale, metrics, residualize

ROOT = Path("/work/users/d/y/dyy12/XuLab")
FASTA = ROOT / "hic" / "data" / "hg38" / "hg38.fa"
TSS = ROOT / "atac_omniatac" / "genome" / "files" / "tss__ENCFF766FGL.bed.gz"
OUT = ROOT / "downstream" / "tf_hitag_pearson" / "bin1k_seq_regress"
CDIR = COL / "covariates"


def read_fasta(path: Path):
    name, chunks = None, []
    with open(path, "rb") as fh:
        for ln in fh:
            if ln.startswith(b">"):
                if name is not None:
                    yield name, b"".join(chunks).upper()
                name, chunks = ln[1:].split()[0].decode(), []
            else:
                chunks.append(ln.rstrip())
    if name is not None:
        yield name, b"".join(chunks).upper()


def covariates() -> dict[str, np.ndarray]:
    names = ["tss_log10dist", "cpg_count", "gc_frac"]
    if all((CDIR / f"{n}.npy").is_file() for n in names):
        return {n: np.load(CDIR / f"{n}.npy") for n in names}
    chroms, starts, ends = load_regions(REGIONS)
    n = len(chroms)
    cpg = np.zeros(n, np.float32); gc = np.full(n, np.nan, np.float32); dist = np.full(n, 7.0, np.float32)
    idx = {}
    for c in np.unique(chroms):
        idx[c] = np.where(chroms == c)[0]
    tss: dict[str, list[int]] = {}
    with gzip.open(TSS, "rt") as fh:
        for ln in fh:
            f = ln.split("\t")
            tss.setdefault(f[0], []).append(int(f[1]))
    for c, ii in idx.items():
        if c in tss:
            t = np.sort(np.array(tss[c]))
            mid = (starts[ii] + ends[ii]) // 2
            p = np.searchsorted(t, mid)
            d = np.minimum(np.abs(mid - t[np.clip(p - 1, 0, len(t) - 1)]), np.abs(t[np.clip(p, 0, len(t) - 1)] - mid))
            dist[ii] = np.log10(d + 100)
    for c, seq in read_fasta(FASTA):
        if c not in idx:
            continue
        ii = idx[c]
        s = np.frombuffer(seq, dtype=np.uint8)
        isgc = ((s == ord("G")) | (s == ord("C"))).astype(np.int32)
        isn = (s == ord("N")).astype(np.int32)
        dinuc = np.zeros(len(s), np.int32)
        dinuc[:-1] = ((s[:-1] == ord("C")) & (s[1:] == ord("G")))
        cg, cn, cc = np.r_[0, np.cumsum(isgc)], np.r_[0, np.cumsum(isn)], np.r_[0, np.cumsum(dinuc)]
        a = np.clip(starts[ii], 0, len(s)); b = np.clip(ends[ii], 0, len(s))
        valid = (b - a) - (cn[b] - cn[a])
        gc[ii] = np.where(valid > 0, (cg[b] - cg[a]) / np.maximum(valid, 1), np.nan)
        cpg[ii] = cc[b] - cc[a]
        print(f"  {c} done", flush=True)
    gc[np.isnan(gc)] = np.nanmean(gc)
    CDIR.mkdir(parents=True, exist_ok=True)
    out = {"tss_log10dist": dist, "cpg_count": cpg, "gc_frac": gc}
    for k, v in out.items():
        np.save(CDIR / f"{k}.npy", v)
    return out


def design(cols: list[np.ndarray]) -> np.ndarray:
    parts = [np.ones(len(cols[0]), np.float32)]
    for v in cols:
        v = ((v - v.mean()) / (v.std() or 1)).astype(np.float32)
        parts += [v, v ** 2, v ** 3]
    return np.column_stack(parts)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cov = covariates()
    cpg_log = np.log1p(cov["cpg_count"])
    seqX = design([cov["tss_log10dist"], cpg_log, cov["gc_frac"]])
    fullX = np.column_stack([seqX, design([logscale(atac_column())])[:, 1:]])
    all_tfs = sorted(p.stem for p in (COL / "raw").glob("*.npy"))
    pred_tfs = [t for t in sorted(p.stem for p in (COL / "pred").glob("*.npy")) if t in all_tfs]
    ii = [all_tfs.index(t) for t in pred_tfs]
    raw0, imp0, pred0 = load("raw", all_tfs), load("imputed", all_tfs), load("pred", pred_tfs)
    lines = []
    sets = {}
    off = ~np.eye(len(pred_tfs), dtype=bool)
    for tag, X in [("before", None), ("promoter_CpG_GC", seqX), ("promoter_CpG_GC_ATAC", fullX)]:
        if X is None:
            raw, imp, pred = raw0, imp0, pred0
        else:
            raw, r2r = residualize(raw0, X); imp, r2i = residualize(imp0, X); pred, r2p = residualize(pred0, X)
            lines.append(f"[{tag}] variance explained (median): raw {np.median(r2r):.3f} imputed {np.median(r2i):.3f} pred {np.median(r2p):.3f}")
        W = {k: cross(M, M) for k, M in [("raw", raw[:, ii]), ("imputed", imp[:, ii]), ("pred", pred)]}
        C = {"imputed_vs_pred": cross(imp[:, ii], pred), "raw_vs_pred": cross(raw[:, ii], pred),
             "raw_vs_imputed_79": cross(raw, imp)}
        for k, M in W.items():
            lines.append(f"[{tag}] within {k}, 43 TFs: median r {np.median(M[off]):.3f}")
            write_tsv(OUT / f"within_{k}_{tag}.tsv", pred_tfs, pred_tfs, M)
        for k, M in C.items():
            lines.append(f"[{tag}] {k}: {metrics(M)}")
            write_tsv(OUT / f"{k}_{tag}.tsv", all_tfs if k.endswith("79") else pred_tfs,
                      all_tfs if k.endswith("79") else pred_tfs, M)
        sets[tag] = (W, C)
        print("\n".join(lines[-7:]), flush=True)
        if X is not None:
            del raw, imp, pred
    R0 = sets["before"][1]["imputed_vs_pred"]
    o = np.argsort(R0.mean(0) + R0.mean(1))
    titles = {"before": "log scale", "promoter_CpG_GC": "promoter/CpG/GC removed", "promoter_CpG_GC_ATAC": "+ ATAC removed"}
    fig, ax = plt.subplots(3, 4, figsize=(26, 18))
    for r, tag in enumerate(sets):
        W, C = sets[tag]
        for c, (k, M) in enumerate([("Imputed TF vs TF", W["imputed"]), ("Predicted TF vs TF", W["pred"]),
                                    ("Raw TF vs TF", W["raw"]), ("Imputed vs predicted", C["imputed_vs_pred"])]):
            M = M[np.ix_(o, o)]
            t = f"{k}, {titles[tag]}\n" + (f"median r = {np.median(M[off]):.2f}" if c < 3 else
                  f"own best {sum(int(M[i].argmax()==i) for i in range(len(M)))}/{len(M)} rows")
            heat(ax[r, c], M, t, diag=(c == 3))
    plt.tight_layout(); plt.savefig(OUT / "seq_regress_summary.png", dpi=100)
    (OUT / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
