#!/usr/bin/env python3
"""Run fill_slide_loop_table.py on a different pair of Peakachu loop files.

  python fill_slide_loop_table_loops.py --fine 5kb.bedpe --coarse 10kb.bedpe [fill_slide_loop_table args]

Everything else (±30 kb padding, >25 kb filter, same-chromosome null) is unchanged.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fill_slide_loop_table as F  # noqa: E402

ap = argparse.ArgumentParser(add_help=False)
ap.add_argument("--fine", type=Path, required=True)
ap.add_argument("--coarse", type=Path, required=True)
known, rest = ap.parse_known_args()
F.FINE, F.COARSE = known.fine, known.coarse
print(f"fine={F.FINE}\ncoarse={F.COARSE}", flush=True)
sys.argv = [sys.argv[0]] + rest
raise SystemExit(F.main())
