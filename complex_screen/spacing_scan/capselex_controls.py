#!/usr/bin/env python3
"""CAP-SELEX positive controls for the spacing scan (Xie et al. 2025, Supp. Table S7).

Each control is tested at its own published arrangement only, with the CAP-SELEX half-site cores as motifs
(one-hot k-mers, so MOODS p < 1e-3 allows about one mismatch), in the pair's 293T co-bound windows built
exactly as in scan_pairs.py (merged windows, repeat filter, local background, GC x CpG stratified swap).
The expected orientation and gap are read off by scanning the composite itself, so they use the scan's own
conventions. A palindromic core (E-box) makes two orientations equivalent; both are counted.
Also reports the rank of the expected bin among every orientation x gap 1-29 bin (by fold).

  python capselex_controls.py --run-dir RUN --out capselex_controls.tsv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scan_pairs as sp  # noqa: E402
import spacing_lib as sl  # noqa: E402

CONTROLS = [  # pair, TF A, TF B, core A, core B, composite as published (A core, gap N, B core)
    ("FOXK1-MLX", "FOXK1", "MLX", "TAAACA", "CACGTG", "TAAACA" + "N" * 7 + "CACGTG"),
    ("HOXD10-SREBF2", "HOXD10", "SREBF2", "TTTACG", "CACGCC", "TTTACG" + "N" * 2 + "CACGCC"),
    ("MLX-MSX2", "MLX", "MSX2", None, None, None),
]
N_PERM = 5000


def onehot(k):
    return sl._prob([[1.0 if b == c else 0.0 for c in "ACGT"] for b in k])


def expected_bins(ca, cb, comp):
    """orientation codes and gap of the composite, in the scan's frame (A on +)"""
    rng = np.random.default_rng(0)
    flank = lambda n: "".join(rng.choice(list("ACGT"), n))
    s = flank(40) + comp.replace("N", "A") + flank(40)
    bg = [0.25] * 4
    ha, hb = sl.scan([s], ca, bg, 1e-4), sl.scan([s], cb, bg, 1e-4)
    ha = ha[(ha.pos >= 38) & (ha.pos <= 42)]
    codes, gaps = set(), set()
    for x in ha.itertuples():
        for y in hb.itertuples():
            g, c = sl.config(np.array([x.pos]), np.array([x.plus]), len(ca), np.array([y.pos]), np.array([y.plus]), len(cb))
            if 0 <= g[0] <= 29:
                codes.add(int(c[0]))
                gaps.add(int(g[0]))
    pal = sl.consensus(cb) == sl.consensus(sl.trim(cb[::-1, ::-1]))
    if pal:  # palindromic B: mirror orientation is the same site
        codes |= {{0: 1, 1: 0, 2: 3, 3: 2}[c] for c in list(codes)}
    return sorted(codes), sorted(gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cfg = sp.cfg_of(a.run_dir)
    rows = []
    for pair, ta, tb, ka, kb, comp in CONTROLS:
        pa, pb = sp.peaks(cfg, ta), sp.peaks(cfg, tb)
        base = dict(pair=pair, peaks_a=len(pa), peaks_b=len(pb), core_a=ka, core_b=kb, composite=comp)
        if ka is None or len(pa) == 0 or len(pb) == 0:
            rows.append(dict(base, note="untestable: no peaks for " + (tb if len(pb) == 0 else ta)))
            continue
        ca, cb = onehot(ka), onehot(kb)
        codes, gaps = expected_bins(ca, cb, comp)
        sets, info = sp.regions(cfg, ta, tb)
        seqs = sl.fetch_masked(sets["cobound"], sp.genome(cfg))[0]
        bg, stt = sl.local_bg(seqs), sl.strata(seqs)
        d = sl.SpacingData(sl.scan(seqs, ca, bg, 1e-3), sl.scan(seqs, cb, bg, 1e-3), len(ca), len(cb), stt)
        r = dict(base, cobound_windows=len(seqs), n_both=d.n,
                 expected=f"{'|'.join(sl.ORIENTS[c] for c in codes)}:{','.join(map(str, gaps))}")
        if d.n:
            rng = np.random.default_rng(3)
            j = gaps[0] - sl.GAP_MIN - sl.TOL
            stat = lambda w: w[:, codes, j].any(axis=1).sum()
            obs = stat(sl.SpacingData.windowed(d.presence()))
            nul = np.array([stat(sl.SpacingData.windowed(d.presence(d.null_donor(rng)))) for _ in range(N_PERM)])
            _, oball, mean, _ = d.scan_all(1000, 5)
            cent = np.arange(sl.GAP_MIN + sl.TOL, sl.GAP_MAX - sl.TOL + 1)
            keep = (cent >= 1) & (cent <= 29)
            fold = oball[:, keep] / np.maximum(mean[:, keep], 1e-9)
            rank = int((fold > fold[codes[0], gaps[0] - 1]).sum()) + 1
            r.update(observed=int(obs), expected_null=round(float(nul.mean()), 2),
                     fold=round(obs / nul.mean(), 2) if nul.mean() else np.nan,
                     p=(1 + (nul >= obs).sum()) / (1 + N_PERM), rank_of_expected_bin=f"{rank} of {fold.size}",
                     windows_needed_note="about 5-20 windows carrying the arrangement are detectable (her calibration)")
        rows.append(r)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, sep="\t", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
