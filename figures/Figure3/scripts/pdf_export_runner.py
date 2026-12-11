"""Run a Figure 3 plotting script so that it also writes an editable PDF (2026-12-11), without changing the script.
Used for superseded drafts whose scripts were pruned from the working tree (taken from git history into a temp copy).
Sets pdf.fonttype = ps.fonttype = 42, svg.fonttype = none and Arial (from $FIG_FONT_DIR) before the script runs, and wraps
Figure.savefig: every .png/.svg/.jpg the script writes is also written as <stem>.pdf from the same figure (vector, embedded
TrueType text, one text object per string). The script's own outputs are unchanged.
With PDF_EXPORT_OUTDIR set, every figure and every table the script writes (savefig, DataFrame.to_csv / to_excel) goes to that
folder under its own file name instead, so re-running an old script cannot overwrite current files.
  [PDF_EXPORT_OUTDIR=<dir>] python pdf_export_runner.py <script.py> [script args ...]"""
import glob, os, runpy, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.figure import Figure
for f in glob.glob(os.path.join(os.environ.get("FIG_FONT_DIR", "/work/users/d/y/dyy12/fonts/arial"), "*.ttf")): fm.fontManager.addfont(f)
BASE = {"pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none"}
plt.rcParams.update(BASE)
RED = os.environ.get("PDF_EXPORT_OUTDIR")
def _redir(p):
    if RED and isinstance(p, (str, Path)):
        Path(RED).mkdir(parents=True, exist_ok=True); return str(Path(RED) / Path(p).name)
    return p
import pandas as pd
for _m in ("to_csv", "to_excel"):
    _f = getattr(pd.DataFrame, _m)
    def _w(self, path=None, *a, _f=_f, **kw): return _f(self, _redir(path) if path is not None else path, *a, **kw)
    setattr(pd.DataFrame, _m, _w)
_orig = Figure.savefig
def savefig(self, fname, *a, **kw):
    fname = _redir(fname)
    r = _orig(self, fname, *a, **kw)
    if isinstance(fname, (str, Path)) and Path(fname).suffix.lower() in (".png", ".svg", ".jpg", ".jpeg"):
        with plt.rc_context(BASE):   # scripts may reset rcParams; force embedded TrueType for the PDF copy
            kw2 = {k: v for k, v in kw.items() if k not in ("format", "metadata", "pil_kwargs")}
            _orig(self, str(Path(fname).with_suffix(".pdf")), *a, **kw2)
    return r
Figure.savefig = savefig
script = sys.argv[1]; sys.argv = sys.argv[1:]
runpy.run_path(script, run_name="__main__")
