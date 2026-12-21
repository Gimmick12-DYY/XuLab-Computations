#!/usr/bin/env python3
# -----------------------------------------------------------------------------
# summarize.py   (de novo on lab hg38 MACS2 peaks, step 3)
#
# One row per TF from out/denovo/<TF>/ranked_annotated.tsv (+ full tomtom.tsv):
#   - top motif by held-out AUROC and its best database match
#   - own-motif rank: best AUROC rank of any candidate matching the TF's own
#     database motif (TOMTOM q <= MAX_Q); the control check (pass = rank <= 3)
#   - novel shortlist: pass == True, no database match at q <= MAX_Q,
#     AUROC >= MIN_AUROC
#   python summarize.py --out-root out --tfs tfs.txt
# -----------------------------------------------------------------------------
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def read_tsv(p: Path):
    with p.open() as fh:
        rows = [ln.rstrip("\n").split("\t") for ln in fh if ln.strip() and not ln.startswith("#")]
    return rows[0], rows[1:]


def tf_of(target: str) -> str:
    """'h12|CTCF.H12CORE.0.P.B' -> CTCF; 'cdbk|ZNF507...' -> ZNF507."""
    t = target.split("|", 1)[-1]
    return re.split(r"[._\s]", t, 1)[0].upper()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--tfs", type=Path, required=True)
    ap.add_argument("--max-q", type=float, default=0.05)
    ap.add_argument("--min-auroc", type=float, default=0.6)
    args = ap.parse_args()

    counts = {}
    sc = args.out_root / "sites" / "site_counts.tsv"
    if sc.is_file():
        h, rows = read_tsv(sc)
        counts = {r[0]: dict(zip(h, r)) for r in rows}

    out_rows, novel_rows = [], []
    for ln in args.tfs.read_text().splitlines():
        if not ln.strip():
            continue
        tf, role = ln.split("\t")[:2]
        d = args.out_root / "denovo" / tf
        c = counts.get(tf, {})
        base = {"tf": tf, "role": role, "n_disc": c.get("n_disc", ""), "n_held": c.get("n_held", "")}
        ann = d / "ranked_annotated.tsv"
        if not ann.is_file():
            out_rows.append({**base, "status": "missing"})
            continue
        h, rows = read_tsv(ann)
        ix = {k: i for i, k in enumerate(h)}
        rows.sort(key=lambda r: -float(r[ix["auroc"]]))
        # own-motif matches from the full TOMTOM table, not just the best hit
        own = set()
        tt = d / "tomtom" / "tomtom.tsv"
        if tt.is_file():
            th, trows = read_tsv(tt)
            for r in trows:
                if len(r) > 5 and tf_of(r[1]) == tf and float(r[5]) <= args.max_q:
                    own.add(r[0])
        own_rank = next((i + 1 for i, r in enumerate(rows) if r[ix["motif_id"]] in own), "")
        top = rows[0]
        novel = [r for r in rows if r[ix["pass"]] == "True"
                 and not (r[ix["tomtom_best"]] and float(r[ix["tomtom_q"]]) <= args.max_q)
                 and float(r[ix["auroc"]]) >= args.min_auroc]
        for r in novel:
            novel_rows.append({"tf": tf, "role": role, "motif_id": r[ix["motif_id"]],
                               "consensus": r[ix["name"]], "width": r[ix["width"]],
                               "info_bits": r[ix["info_bits"]], "auroc": r[ix["auroc"]],
                               "auprc": r[ix["auprc"]], "nearest_db": r[ix["tomtom_best"]],
                               "nearest_q": r[ix["tomtom_q"]]})
        out_rows.append({**base, "status": "done", "n_candidates": len(rows),
                         "top_motif": top[ix["name"]], "top_auroc": top[ix["auroc"]],
                         "top_match": top[ix["tomtom_best"]], "top_match_q": top[ix["tomtom_q"]],
                         "top_pass": top[ix["pass"]], "own_motif_rank": own_rank,
                         "n_novel": len(novel),
                         "best_novel": novel[0][ix["name"]] if novel else "",
                         "best_novel_auroc": novel[0][ix["auroc"]] if novel else ""})

    cols = ["tf", "role", "status", "n_disc", "n_held", "n_candidates", "top_motif", "top_auroc",
            "top_match", "top_match_q", "top_pass", "own_motif_rank", "n_novel", "best_novel",
            "best_novel_auroc"]
    with (args.out_root / "summary.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", restval="")
        w.writeheader(); w.writerows(out_rows)
    ncols = ["tf", "role", "motif_id", "consensus", "width", "info_bits", "auroc", "auprc",
             "nearest_db", "nearest_q"]
    with (args.out_root / "novel_candidates.tsv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, ncols, delimiter="\t")
        w.writeheader(); w.writerows(novel_rows)
    ctrl = [r for r in out_rows if r["role"] == "control"]
    ok = sum(1 for r in ctrl if r.get("own_motif_rank") not in ("", None) and int(r["own_motif_rank"]) <= 3)
    print(f"[summary] {sum(r['status'] == 'done' for r in out_rows)}/{len(out_rows)} TFs done; "
          f"controls with own motif in top 3: {ok}/{len(ctrl)}; novel candidates: {len(novel_rows)} "
          f"in {len({r['tf'] for r in novel_rows})} TFs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
