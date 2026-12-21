#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# prep_raw_regions.py
#
# Raw-data region sets for the Codebook AME run, built so they mirror the imputed
# OCR run exactly (same 1 kb grid, same open-chromatin mask, same background rule):
#
#   --mode peaks : the lab's raw MACS2 q<0.05 narrowPeak, kept only where the peak
#                  overlaps an open bin (imputed peaks come from the open-masked
#                  matrix). Background = open bins minus peak bins (+flank), merged
#                  (= call_imputed_peaks.py --open-bed).
#   --mode bins  : top-N raw bins by summed reads, restricted to open bins (imputed
#                  matrix is open-masked). Background = open bins minus these bins
#                  (+flank), unmerged (= emit_bins_bed.py --open-bed).
#
# Writes the BED names motif_enrichment.sbatch reuses: <out-dir>/<tf>.imputed_peaks.bed
# and <out-dir>/<tf>.background.bed (peaks mode also copies the narrowPeak to
# <out-dir>/peaks/<tf>_qcut_peaks.narrowPeak so the sbatch's reuse branch fires).
# Exit 3 if fewer than --min-peaks foreground regions.
# -----------------------------------------------------------------------------
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

_ROOT = Path("/work/users/d/y/dyy12/XuLab")
for p in (_ROOT / "downstream", _ROOT / "unified" / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from peak_coverage import load_per_bin_signal  # noqa: E402
from call_imputed_peaks import merge_sorted_bins, parse_narrowpeak  # noqa: E402
from _regions import bins_overlap_bed, load_bed_intervals, parse_region_names  # noqa: E402


def flank_excl(mask, chroms, flank):
    excl = mask.copy()
    for sh in range(1, flank + 1):
        l = np.zeros(len(mask), bool); r = np.zeros(len(mask), bool)
        l[:-sh] = mask[sh:] & (chroms[:-sh] == chroms[sh:])
        r[sh:] = mask[:-sh] & (chroms[sh:] == chroms[:-sh])
        excl |= l | r
    return excl


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("peaks", "bins"), required=True)
    ap.add_argument("--tf", required=True)
    ap.add_argument("--matrix-dir", type=Path, required=True, help="raw mm/ dir (grid + bin signal)")
    ap.add_argument("--narrowpeak", type=Path, default=None, help="raw MACS2 peaks (peaks mode)")
    ap.add_argument("--open-bed", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--top-n", type=int, default=20000)
    ap.add_argument("--min-peaks", type=int, default=200)
    ap.add_argument("--flank-bp", type=int, default=500)
    args = ap.parse_args()

    signal, regions, kind, _ = load_per_bin_signal(args.matrix_dir)
    chroms, starts, ends = parse_region_names(regions)
    open_mask = bins_overlap_bed(chroms, starts, ends, load_bed_intervals(args.open_bed))
    bin_w = int(np.median(ends - starts)) or 1000
    flank = max(0, int(np.ceil(args.flank_bp / bin_w)))
    print(f"[{args.tf}] {len(regions)} bins (kind={kind}); open bins={int(open_mask.sum())}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_bed = args.out_dir / f"{args.tf}.imputed_peaks.bed"
    bg_bed = args.out_dir / f"{args.tf}.background.bed"

    if args.mode == "peaks":
        if args.narrowpeak is None or not args.narrowpeak.is_file():
            raise SystemExit(f"narrowPeak not found: {args.narrowpeak}")
        peaks = parse_narrowpeak(args.narrowpeak)
        open_iv: dict[str, list[tuple[int, int]]] = {}
        for i in np.flatnonzero(open_mask):
            open_iv.setdefault(str(chroms[i]), []).append((int(starts[i]), int(ends[i])))
        # peak kept iff it overlaps an open bin (bins are a regular grid from 0)
        open_keys = {(c, s // bin_w) for c, ivs in open_iv.items() for s, _ in ivs}
        kept = [p for p in peaks
                if any((p[0], b) in open_keys for b in range(p[1] // bin_w, (p[2] - 1) // bin_w + 1))]
        print(f"[{args.tf}] raw peaks {len(peaks)} -> {len(kept)} overlapping open bins", flush=True)
        if len(kept) < args.min_peaks:
            print(f"[{args.tf}] INSUFFICIENT: {len(kept)} < --min-peaks {args.min_peaks}", flush=True)
            raise SystemExit(3)
        kept.sort(key=lambda r: (r[0], r[1]))
        with out_bed.open("w") as fh:
            for k, (c, s, e, sig) in enumerate(kept):
                fh.write(f"{c}\t{s}\t{e}\t{args.tf}_p{k}\t{sig:.6g}\t.\n")
        peak_iv: dict[str, list[tuple[int, int]]] = {}
        for c, s, e, _ in kept:
            peak_iv.setdefault(c, []).append((s, e))
        excl = flank_excl(bins_overlap_bed(chroms, starts, ends, peak_iv), chroms, flank)
        bg = merge_sorted_bins(chroms, starts, ends, np.flatnonzero(open_mask & ~excl))
        with bg_bed.open("w") as fh:
            for k, (c, s, e) in enumerate(bg):
                fh.write(f"{c}\t{s}\t{e}\t{args.tf}_bg{k}\t0\t.\n")
        (args.out_dir / "peaks").mkdir(exist_ok=True)
        shutil.copyfile(args.narrowpeak, args.out_dir / "peaks" / f"{args.tf}_qcut_peaks.narrowPeak")
        print(f"[{args.tf}] wrote {len(kept)} peaks, {len(bg)} merged bg intervals", flush=True)
    else:
        nz = np.flatnonzero((signal > 0) & open_mask)
        if args.top_n and nz.size > args.top_n:
            keep = nz[np.argpartition(signal[nz], -args.top_n)[-args.top_n:]]
        else:
            keep = nz
        print(f"[{args.tf}] {nz.size} nonzero open bins -> {keep.size}", flush=True)
        if keep.size < args.min_peaks:
            print(f"[{args.tf}] INSUFFICIENT: {keep.size} < --min-peaks {args.min_peaks}", flush=True)
            raise SystemExit(3)
        order = keep[np.lexsort((starts[keep], chroms[keep]))]
        with out_bed.open("w") as f:
            for k, i in enumerate(order):
                f.write(f"{chroms[i]}\t{int(starts[i])}\t{int(ends[i])}\t{args.tf}_b{k}\t{signal[i]:.6g}\t.\n")
        reg_mask = np.zeros(len(regions), bool); reg_mask[keep] = True
        bg = np.flatnonzero(open_mask & ~flank_excl(reg_mask, chroms, flank))
        bg = bg[np.lexsort((starts[bg], chroms[bg]))]
        with bg_bed.open("w") as f:
            for k, i in enumerate(bg):
                f.write(f"{chroms[i]}\t{int(starts[i])}\t{int(ends[i])}\t{args.tf}_bg{k}\t0\t.\n")
        print(f"[{args.tf}] wrote {order.size} bins, {bg.size} bg bins", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
