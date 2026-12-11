"""Editable-PDF check for the Figure 3 PDF pack (2026-12-11). For every PDF given (files or folders, recursive):
fonts = every font must be embedded TrueType (pdffonts type "TrueType" or "CID TrueType", emb = yes); no Type 3.
text  = PyMuPDF get_text("dict") spans; a PDF fails the glyph-split test if any line has >= 3 consecutive one-character spans
        (one text box per glyph), and the share of one-character alphabetic spans among all spans is reported.
PDFs with no text at all are reported as "no text" (pure graphics), not failed. Writes a TSV.
  PYTHONPATH=/work/users/d/y/dyy12/pylib/pdfcheck python check_pdf_text.py out.tsv <pdf or folder> ...   (Longleaf, hic env)"""
import subprocess, sys
from pathlib import Path
import pymupdf
rows = []
paths = []
for a in sys.argv[2:]:
    p = Path(a); paths += sorted(p.rglob("*.pdf")) if p.is_dir() else [p]
for p in paths:
    out = subprocess.run(["pdffonts", str(p)], capture_output=True, text=True).stdout.splitlines()[2:]
    fonts = []
    for ln in out:
        x = ln.split()
        if len(x) < 5: continue
        # name type [encoding...] emb sub uni object ID
        emb = x[-5]; typ = " ".join(x[1:3]) if x[1] in ("CID", "Type") else x[1]
        fonts.append((x[0], typ, emb))
    bad_font = [f for f in fonts if not (f[1].startswith("TrueType") or f[1].startswith("CID TrueType")) or f[2] != "yes"]
    doc = pymupdf.open(p); spans = 0; one = 0; split_lines = 0; example = ""
    for page in doc:
        for b in page.get_text("dict")["blocks"]:
            for l in b.get("lines", []):
                run = 0; worst = 0; chars = []
                for s in l["spans"]:
                    t = s["text"].strip()
                    if not t: continue
                    spans += 1
                    if len(t) == 1 and t.isalpha(): one += 1; run += 1; chars.append(t); worst = max(worst, run)
                    else: run = 0
                if worst >= 3: split_lines += 1; example = example or "".join(chars)[:30]
    status = "no text" if spans == 0 else ("FAIL" if split_lines or bad_font else "ok")
    rows.append((str(p), status, len(fonts), ";".join(sorted({f"{a}|{b}|{c}" for a, b, c in fonts})), spans, one, split_lines, example))
import csv
with open(sys.argv[1], "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["pdf", "status", "n_fonts", "fonts", "text_spans", "one_letter_spans", "glyph_split_lines", "example"]); w.writerows(rows)
from collections import Counter
print(Counter(r[1] for r in rows))
for r in rows:
    if r[1] != "ok": print(r[1], r[0], r[3][:120], r[6], r[7])
