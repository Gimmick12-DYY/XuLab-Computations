#!/usr/bin/env python3
"""Own-motif AME result (Codebook top1, OCR background) for raw vs imputed, peaks and bins.

Raw:     motif_analysis/motif_raw_codebook/{peaks,bins}/<tf>/ame_ocr/<tf>/ame.tsv
Imputed: motif_analysis/{motif,motif_bins}/<tf>/ame_ocr/<tf>/ame.tsv
Per cell: adj_p of the TF's own motif, its rank among enriched motifs, %TP / %FP.
F = run done, own motif not reported; NA = not run (too few regions).
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

MA = Path("/work/users/d/y/dyy12/XuLab/motif_analysis")
TFS = ["ZNF507", "MBD3", "ZNF703", "GLYR1", "FLYWCH1", "ZNF367",
       "ZNF746", "POGK", "ZBTB40", "ZNF606", "ZNF503"]
CONDS = {
    "raw_peaks": MA / "motif_raw_codebook" / "peaks",
    "raw_bins": MA / "motif_raw_codebook" / "bins",
    "imp_peaks": MA / "motif",
    "imp_bins": MA / "motif_bins",
}


def tok(name: str) -> str:
    return re.split(r"[(/_.]", name.strip())[0].lower()


def own(root: Path, tf: str) -> tuple[str, str, str, str]:
    f = root / tf.lower() / "ame_ocr" / tf.lower() / "ame.tsv"
    if not f.is_file():
        return ("NA", "", "", "")
    n = 0
    with open(f) as fh:
        for r in csv.DictReader((l for l in fh if not l.startswith("#")), delimiter="\t"):
            if not r.get("rank", "").strip().isdigit():
                continue
            n += 1
            if tok(r.get("motif_ID", "") or r.get("motif_alt_ID", "")) == tf.lower():
                return (r["adj_p-value"], f"{r['rank']}/", r.get("%TP", ""), r.get("%FP", ""))
    return ("F", "", "", "")


def main() -> int:
    out = MA / "motif_raw_codebook" / "raw_vs_imputed_codebook_ocr.tsv"
    hdr = ["TF"]
    for c in CONDS:
        hdr += [f"{c}_adjp", f"{c}_rank", f"{c}_pctTP", f"{c}_pctFP"]
    rows = []
    for tf in TFS:
        row = [tf]
        for c, root in CONDS.items():
            p, rk, tp, fp = own(root, tf)
            if rk:
                # total enriched motifs reported in that run
                f = root / tf.lower() / "ame_ocr" / tf.lower() / "ame.tsv"
                tot = sum(1 for l in open(f) if l.split("\t")[0].strip().isdigit())
                rk = f"{rk}{tot}"
            row += [p, rk, tp, fp]
        rows.append(row)
    with open(out, "w") as fh:
        fh.write("\t".join(hdr) + "\n")
        for r in rows:
            fh.write("\t".join(r) + "\n")
    for r in [hdr] + rows:
        print("\t".join(r))
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
