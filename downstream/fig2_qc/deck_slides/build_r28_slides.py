"""Add a 12/21/26 section with the round 28 Fig 2 tornado plots (shared sites) to the TOP of the local deck.

Figures are placed as made (figures_fig2_qc/fig2_final/fig2_tornado_r28_shared_*.png): for raw and imputed,
the fold >= 1.2 (main) and no-fold-filter versions, each as tornado then aggregate profile.
Usage: python3 build_r28_slides.py "<deck.pptx>"   (edits in place, no backup)
"""
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

DECK = Path(sys.argv[1])
FIG = Path.home() / "Desktop/HEK293T-ATGTAG/figures_fig2_qc/fig2_final"
TAG = "FIG2R28"
INK, GREY = RGBColor(0x26, 0x26, 0x26), RGBColor(0x59, 0x59, 0x59)

PANELS = [  # (file stem, title, subtitle)
    ("raw_fc12", "Raw, fold \u2265 1.2 (main)",
     "Bulk ChIP own-first: CTCF 1.00, all others 0.00; p 0.250, without CTCF 0.192"),
    ("raw", "Raw, no fold filter",
     "Bulk ChIP own-first: CTCF 1.00, MAZ 0.00, ZBTB7A 0.01, ZIC2 0.00, ZNF282 0.00, ZNF777 0.10; p 0.228, without CTCF 0.142"),
    ("imputed_fc12", "Imputed, fold \u2265 1.2 (main)",
     "Bulk ChIP own-first: CTCF 0.00, MAZ 0.00, ZBTB7A 0.00, ZIC2 0.01, ZNF282 0.07, ZNF777 0.10; p 0.919, without CTCF 0.900"),
    ("imputed", "Imputed, no fold filter",
     "Bulk ChIP own-first: CTCF 0.02, MAZ 0.02, ZBTB7A 0.00, ZIC2 0.00, ZNF282 0.91, ZNF777 0.32; p 0.621, without CTCF 0.500"),
]
NOTE = ("Round 28 (shared sites): up to 2,000 sites per TF, sites NOT exclusive; every site is a site of >= 2 of the 6 TFs "
        "(CTCF, MAZ, ZBTB7A, ZIC2, ZNF282, ZNF777), so sites may repeat across blocks and our own columns are high by selection. "
        "Raw = lab MACS2 peaks, our raw TF vs the 78-TF pool; imputed = 1 kb imputed bins (top 5% own), TF vs the other 78. "
        "Own-first = share of the block's sites where that TF's bulk ChIP is highest among the 6. Aggregate plots: red = own block. "
        "Source: ~/Desktop/HEK293T-ATGTAG/figures_fig2_qc/fig2_final/fig2_tornado_r28_shared_{}.png (also pages 25-28 of fig2_tornado_overview.pdf).")

prs = Presentation(str(DECK))
if any(TAG in sh.name for s in prs.slides for sh in s.shapes):
    sys.exit("round 28 slides already in the deck; nothing done")
L_TITLE = next(l for l in prs.slide_layouts if l.name == "Title Slide")
L_BODY = next(l for l in prs.slide_layouts if l.name == "Title and Content")


def text(slide, name, x, y, w, h, s, size, color=INK, bold=False):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tb.name = f"{TAG}-{name}"
    tb.text_frame.word_wrap = True
    r = tb.text_frame.paragraphs[0].add_run()
    r.text = s
    r.font.size, r.font.name, r.font.bold = Pt(size), "Cambria", bold
    r.font.color.rgb = color


new = []
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "12/21/26 Fig 2 QC: tornado plots, round 28"
s.shapes.title.name = f"{TAG}-divider"
sub = [ph for ph in s.placeholders if ph.placeholder_format.idx == 1][0]
sub.text = "Shared sites: every site is a site of \u2265 2 of the 6 TFs; raw and imputed, fold \u2265 1.2 and no fold filter"
new.append(s)

for stem, title, subtitle in PANELS:
    for kind in ("", "_agg"):
        f = FIG / f"fig2_tornado_r28_shared_{stem}{kind}.png"
        s = prs.slides.add_slide(L_BODY)
        for ph in list(s.placeholders):
            ph._element.getparent().remove(ph._element)
        text(s, "title", 0.17, 0.12, 12.9, 0.57,
             f"Quality Control- tornado round 28 \u00b7 {title}" + (" \u00b7 profiles" if kind else ""), 28, bold=True)
        text(s, "subtitle", 0.33, 0.68, 12.69, 0.4, subtitle, 15, color=GREY)
        w, h = Image.open(f).size
        max_w, max_h = 12.9, 6.25
        pw = min(max_w, max_h * w / h)
        pic = s.shapes.add_picture(str(f), Inches((13.333 - pw) / 2), Inches(1.15), width=Inches(pw))
        pic.name = f"{TAG}-fig-{stem}{kind}"
        s.notes_slide.notes_text_frame.text = NOTE.format(stem + kind)
        new.append(s)

lst = prs.slides._sldIdLst
for k, el in enumerate(list(lst)[-len(new):]):
    lst.remove(el)
    lst.insert(k, el)
prs.part.rename_slide_parts([el.rId for el in lst])
prs.save(str(DECK))
print("added", len(new), "slides at top; deck now", len(prs.slides))
