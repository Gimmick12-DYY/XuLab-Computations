#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# prep_sites.py   (de novo on lab hg38 MACS2 peaks, step 1)
#
# Per TF, turn the lab's loose MACS2 calls (p<0.01, no control) into a strict,
# TF-specific site set for de novo discovery, plus a GC-matchable open-chromatin
# background:
#   1. summits with -log10 p >= MIN_LOGP (default 5), chr1-22/X only
#   2. drop summits within 50 bp of a stronger summit of the same TF
#   3. drop ENCODE blacklist, protein-coding exons/3'UTRs (cDNA carryover)
#   4. drop summits covered by strong peaks of > SHARED_FRAC of all TFs
#      (shared open sites = the accessibility wash)
#   5. split by chromosome: odd + chrX = discovery, even = held-out scoring;
#      keep the top TOP_N per split by -log10 p; window = summit +/- 50 bp
# Background = union ATAC region centres +/- 50 bp, minus blacklist/exons and
# minus the TF's own strong peaks, split the same way.
#
#   python prep_sites.py --macs2-root /vast/.../macs2 --out-root out/sites ...
# -----------------------------------------------------------------------------
from __future__ import annotations

import argparse
import bisect
import gzip
import subprocess
from pathlib import Path

CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
DISC = {f"chr{i}" for i in range(1, 23, 2)} | {"chrX"}


def opener(p: Path):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)


def bedtools(args: list[str], out: Path) -> None:
    with out.open("w") as fh:
        subprocess.run(["bedtools", *args], stdout=fh, check=True)


def read_strong(np_path: Path, min_logp: float):
    """narrowPeak -> list of (chrom, summit, logp, fc, start, end)."""
    rows = []
    with opener(np_path) as fh:
        for ln in fh:
            f = ln.rstrip("\n").split("\t")
            if f[0] not in CHROMS:
                continue
            logp = float(f[7])
            if logp < min_logp:
                continue
            s, e = int(f[1]), int(f[2])
            rows.append((f[0], s + int(f[9]), logp, float(f[6]), s, e))
    return rows


def dedup(rows, gap: int = 50):
    """Greedy by strength: drop a summit within `gap` bp of a kept one."""
    kept, taken = [], {c: [] for c in CHROMS}
    for r in sorted(rows, key=lambda r: (-r[2], -r[3])):
        pos = taken[r[0]]
        i = bisect.bisect_left(pos, r[1] - gap)
        if i < len(pos) and pos[i] <= r[1] + gap:
            continue
        bisect.insort(pos, r[1])
        kept.append(r)
    return kept


def write_points(rows, path: Path) -> None:
    with path.open("w") as fh:
        for i, r in enumerate(sorted(rows, key=lambda r: (r[0], r[1]))):
            fh.write(f"{r[0]}\t{r[1]}\t{r[1] + 1}\t{r[2]:.3f}\t{r[3]:.3f}\n")


def read_points(path: Path):
    out = []
    with path.open() as fh:
        for ln in fh:
            f = ln.split("\t")
            out.append((f[0], int(f[1]), float(f[3]), float(f[4])))
    return out


def write_windows(rows, path: Path, flank: int, tag: str) -> int:
    with path.open("w") as fh:
        for i, r in enumerate(sorted(rows, key=lambda r: (r[0], r[1]))):
            fh.write(f"{r[0]}\t{r[1] - flank}\t{r[1] + flank + 1}\t{tag}_{i}\t{r[2]:.3f}\t+\n")
    return len(rows)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--macs2-root", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--blacklist", type=Path, required=True)
    ap.add_argument("--homer-annotation", type=Path, required=True,
                    help="HOMER <genome>.basic.annotation (exons = E and 3UTR rows)")
    ap.add_argument("--atac", type=Path, required=True)
    ap.add_argument("--min-logp", type=float, default=5.0)
    ap.add_argument("--shared-frac", type=float, default=0.5)
    ap.add_argument("--top-n", type=int, default=5000)
    ap.add_argument("--flank", type=int, default=50)
    args = ap.parse_args()

    out = args.out_root
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)

    # ---- shared annotation: exons and blacklist ------------------------------
    exon = work / "exons_3utr.bed"
    with opener(args.homer_annotation) as fh, (work / "exons.unsorted.bed").open("w") as w:
        for ln in fh:
            f = ln.split("\t")
            if len(f) > 5 and f[5] in ("E", "3UTR") and f[1] in CHROMS:
                w.write(f"{f[1]}\t{int(f[2]) - 1}\t{f[3]}\n")
    bedtools(["sort", "-i", str(work / "exons.unsorted.bed")], work / "exons.sorted.bed")
    bedtools(["merge", "-i", str(work / "exons.sorted.bed")], exon)
    mask = work / "mask.bed"
    with (work / "mask.unsorted.bed").open("w") as w:
        for p in (exon, args.blacklist):
            with opener(p) as fh:
                for ln in fh:
                    f = ln.split("\t")
                    w.write(f"{f[0]}\t{f[1]}\t{f[2].strip()}\n")
    bedtools(["sort", "-i", str(work / "mask.unsorted.bed")], work / "mask.sorted.bed")
    bedtools(["merge", "-i", str(work / "mask.sorted.bed")], mask)

    # ---- per TF strong summits and merged strong peaks -----------------------
    tfs = sorted(d.name[3:] for d in args.macs2_root.iterdir()
                 if d.is_dir() and d.name.startswith("TF."))
    strong, peaks_bed = {}, {}
    for tf in tfs:
        rows = read_strong(args.macs2_root / f"TF.{tf}" / f"TF.{tf}_peaks.narrowPeak",
                           args.min_logp)
        strong[tf] = (len(rows), dedup(rows))
        raw = work / f"{tf}.peaks.unsorted.bed"
        with raw.open("w") as w:
            for r in rows:
                w.write(f"{r[0]}\t{r[4]}\t{r[5]}\n")
        srt = work / f"{tf}.peaks.sorted.bed"
        bedtools(["sort", "-i", str(raw)], srt)
        peaks_bed[tf] = work / f"{tf}.strong_peaks.bed"
        bedtools(["merge", "-i", str(srt)], peaks_bed[tf])
        raw.unlink(); srt.unlink()
        print(f"[strong] {tf}: {len(rows)} summits, {len(strong[tf][1])} after dedup", flush=True)

    # coverage = number of TFs whose strong peaks cover each base
    allp = work / "all_strong_peaks.bed"
    with (work / "all.unsorted.bed").open("w") as w:
        for tf in tfs:
            w.write(peaks_bed[tf].read_text())
    bedtools(["sort", "-i", str(work / "all.unsorted.bed")], allp)
    genome = work / "genome.txt"
    # chrom sizes are only needed for genomecov; take max end per chrom
    ends = {}
    with allp.open() as fh:
        for ln in fh:
            f = ln.split("\t")
            ends[f[0]] = max(ends.get(f[0], 0), int(f[2]))
    genome.write_text("".join(f"{c}\t{ends[c] + 1000}\n" for c in CHROMS if c in ends))
    cov = work / "tf_coverage.bg"
    bedtools(["genomecov", "-bg", "-i", str(allp), "-g", str(genome)], cov)
    max_tfs = args.shared_frac * len(tfs)
    shared = work / "shared.bed"
    with cov.open() as fh, shared.open("w") as w:
        for ln in fh:
            f = ln.split("\t")
            if int(f[3]) > max_tfs:
                w.write(f"{f[0]}\t{f[1]}\t{f[2]}\n")

    # background pool: union ATAC centres, minus mask
    atac_c = work / "atac_centres.bed"
    with opener(args.atac) as fh, (work / "atac.unsorted.bed").open("w") as w:
        for ln in fh:
            f = ln.split("\t")
            if f[0] not in CHROMS:
                continue
            c = (int(f[1]) + int(f[2])) // 2
            w.write(f"{f[0]}\t{c}\t{c + 1}\t0\t0\n")
    bedtools(["sort", "-i", str(work / "atac.unsorted.bed")], atac_c)
    atac_ok = work / "atac_centres.unmasked.bed"
    bedtools(["intersect", "-v", "-a", str(atac_c), "-b", str(mask)], atac_ok)

    # ---- per TF filtering and split ------------------------------------------
    summary = [("tf", "n_strong", "n_dedup", "n_after_mask", "n_after_shared",
                "n_disc", "n_held", "n_bg_disc", "n_bg_held")]
    for tf in tfs:
        n_strong, rows = strong[tf]
        d = out / tf
        d.mkdir(parents=True, exist_ok=True)
        pts = work / f"{tf}.pts.bed"
        write_points(rows, pts)
        m1 = work / f"{tf}.m1.bed"
        bedtools(["intersect", "-v", "-a", str(pts), "-b", str(mask)], m1)
        m2 = work / f"{tf}.m2.bed"
        bedtools(["intersect", "-v", "-a", str(m1), "-b", str(shared)], m2)
        kept = read_points(m2)
        n_mask = sum(1 for _ in m1.open())
        disc = sorted([r for r in kept if r[0] in DISC], key=lambda r: (-r[2], -r[3]))[:args.top_n]
        held = sorted([r for r in kept if r[0] not in DISC], key=lambda r: (-r[2], -r[3]))[:args.top_n]
        nd = write_windows(disc, d / "disc.bed", args.flank, f"{tf}_d")
        nh = write_windows(held, d / "held.bed", args.flank, f"{tf}_h")

        bg = work / f"{tf}.bg.bed"
        bedtools(["intersect", "-v", "-a", str(atac_ok), "-b", str(peaks_bed[tf])], bg)
        bgr = read_points(bg)
        nbd = write_windows([r for r in bgr if r[0] in DISC], d / "bg_disc.bed", args.flank, f"{tf}_bd")
        nbh = write_windows([r for r in bgr if r[0] not in DISC], d / "bg_held.bed", args.flank, f"{tf}_bh")
        for p in (pts, m1, m2, bg):
            p.unlink()
        summary.append((tf, n_strong, len(rows), n_mask, len(kept), nd, nh, nbd, nbh))
        print(f"[sites] {tf}: strong={n_strong} dedup={len(rows)} mask={n_mask} "
              f"shared={len(kept)} disc={nd} held={nh} bg={nbd}/{nbh}", flush=True)

    with (out / "site_counts.tsv").open("w") as fh:
        for row in summary:
            fh.write("\t".join(map(str, row)) + "\n")
    print(f"[done] {len(tfs)} TFs; shared cutoff > {max_tfs:.1f} TFs -> {out}/site_counts.tsv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
