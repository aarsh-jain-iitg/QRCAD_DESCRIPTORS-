"""
================================================================================
FILE: make_report_pdf.py
================================================================================
PURPOSE:
    Render DOCS/PROJECT_REPORT.md as QRCAD_Project_Report.pdf in the Parikalp
    house style defined by SKILLS/pdf-skill.md: cover page with the abstract,
    a dot-leader contents page, numbered sentence-case sections, and tables
    with left-aligned text and right-aligned numbers.

INPUTS:
    - DOCS/PROJECT_REPORT.md : the report source (a markdown subset: headings,
      paragraphs, pipe tables, bullet / ordered / task lists, one image).
    - DOCS/assets/*.png      : figures referenced by the markdown.
    - logo.png               : the Parikalp mark, drawn on the cover.

OUTPUTS:
    - DOCS/QRCAD_Project_Report.pdf

DEPENDENCIES:
    stdlib      : argparse, html, pathlib, re, sys
    third-party : reportlab>=4
    internal    : (none)

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-06
================================================================================
"""

from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

import reportlab.rl_config as rl_config
from reportlab.lib.colors import HexColor
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.lib.utils import ImageReader
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

rl_config.useA85 = 0                  # binary image streams, ~20% smaller than ASCII85

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MD_PATH = ROOT / "DOCS" / "PROJECT_REPORT.md"
LOGO_PATH = ROOT / "logo.png"
OUT_PDF = ROOT / "DOCS" / "QRCAD_Project_Report.pdf"

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
PAGE_W, PAGE_H = A4
MARGIN = 18 * mm
BODY_W = PAGE_W - 2 * MARGIN

INK = HexColor("#1F2E4D")             # the logo navy
SOFT = HexColor("#5A6680")
ACCENT = HexColor("#B44A15")          # the logo's orange seed, darkened for contrast
SURFACE = HexColor("#F6F4EF")
LINE = HexColor("#D8D2C6")
CODE_INK = HexColor("#7A3A12")

TITLE = "QRCAD"
SUBTITLE = "Project report — retrieval pipeline, delivery, and the BLR re-ranker"
PROJECT_TAG = "QRCAD: training-free 15-descriptor retrieval over folders of CAD parts"
PREPARED_FOR = "Parikalp Solutions Pvt Ltd"
COVER_DATE = "6 December 2026"
RUNNING_HEAD = "QRCAD · Project report"   # top-left of every page after the cover

GLYPH_FIX = {"ℓ": "<i>l</i>"}     # script small l falls back to a black box

TABLE_FONT = 7.6                      # [pt] wide tables only fit at this size
WIDE_TABLE_COLS = 6                   # at or above this, drop to TABLE_FONT


# ── STYLES ────────────────────────────────────────────────────────────────────
def _styles() -> dict[str, ParagraphStyle]:
    """Every paragraph style the report uses, keyed by block kind."""
    body = ParagraphStyle(
        "body", fontName="Times-Roman", fontSize=10, leading=14.4,
        textColor=INK, alignment=TA_JUSTIFY, spaceAfter=7,
    )
    return {
        "body": body,
        "doc_title": ParagraphStyle(
            "doc_title", parent=body, fontName="Helvetica-Bold", fontSize=16, leading=20,
            textColor=INK, alignment=0, spaceAfter=10, keepWithNext=True,
        ),
        "h1": ParagraphStyle(
            "h1", parent=body, fontName="Helvetica-Bold", fontSize=13.5, leading=17,
            textColor=INK, alignment=0, spaceBefore=16, spaceAfter=8,
            keepWithNext=True,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=body, leftIndent=14, bulletIndent=3, spaceAfter=4,
        ),
        "task": ParagraphStyle(
            "task", parent=body, leftIndent=22, bulletIndent=3, spaceAfter=5,
            bulletFontName="Courier", bulletFontSize=9,
        ),
        "cell": ParagraphStyle(
            "cell", parent=body, fontSize=TABLE_FONT, leading=TABLE_FONT + 2.4,
            alignment=0, spaceAfter=0,
        ),
        "cellnum": ParagraphStyle(
            "cellnum", parent=body, fontSize=TABLE_FONT, leading=TABLE_FONT + 2.4,
            alignment=TA_RIGHT, spaceAfter=0,
        ),
        "cellhead": ParagraphStyle(
            "cellhead", parent=body, fontName="Helvetica-Bold", fontSize=TABLE_FONT,
            leading=TABLE_FONT + 2.4, alignment=0, spaceAfter=0,
        ),
        "caption": ParagraphStyle(
            "caption", parent=body, fontName="Times-Italic", fontSize=8.5, leading=11,
            textColor=SOFT, alignment=TA_CENTER, spaceBefore=5, spaceAfter=10,
        ),
        "note": ParagraphStyle(
            "note", parent=body, fontSize=8.5, leading=11.5, textColor=SOFT,
        ),
        "cover_title": ParagraphStyle(
            "cover_title", parent=body, fontName="Times-Bold", fontSize=34, leading=38,
            alignment=0, spaceAfter=4,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub", parent=body, fontName="Times-Italic", fontSize=13.5, leading=18,
            textColor=SOFT, alignment=0, spaceAfter=0,
        ),
        "cover_meta": ParagraphStyle(
            "cover_meta", parent=body, fontSize=10, leading=15, textColor=SOFT,
            alignment=0, spaceAfter=0,
        ),
        "abstract": ParagraphStyle(
            "abstract", parent=body, fontSize=10.5, leading=16, firstLineIndent=0,
        ),
    }


# ── MARKDOWN SUBSET ───────────────────────────────────────────────────────────
def inline(text: str, code_size: float = 8.4) -> str:
    """Markdown inline spans to reportlab markup; everything else is escaped."""
    out = html.escape(text, quote=False)
    for bad, good in GLYPH_FIX.items():          # Times and Symbol cannot draw these
        out = out.replace(bad, good)
    out = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", out)
    out = re.sub(r"(?<!\*)\*([^*]+?)\*(?!\*)", r"<i>\1</i>", out)
    out = re.sub(
        r"`(.+?)`",
        lambda m: f'<font face="Courier" size="{code_size}" color="#7A3A12">'
                  f"{m.group(1)}</font>",
        out,
    )
    return out


def parse(md: str) -> list[tuple[str, object]]:
    """The markdown subset this report uses, as (kind, payload) blocks."""
    lines = md.split("\n")
    blocks: list[tuple[str, object]] = []
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("# ") or re.match(r"^\d{4}-\d{2}-\d{2} · ", line):
            i += 1                                    # title and byline live on the cover
        elif line.strip() == "---":
            blocks.append(("rule", None))
            i += 1
        elif line.startswith("## "):
            blocks.append(("h1", line[3:].strip()))
            i += 1
        elif line.startswith("!["):
            m = re.match(r"!\[(.*?)\]\((.+?)\)", line.strip())
            if m:
                blocks.append(("image", (m.group(2), m.group(1))))
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") and c for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
        elif re.match(r"^(- \[ \]|- |\d+\. )", line):
            items, kind = [], "check" if line.startswith("- [ ]") else (
                "bullet" if line.startswith("- ") else "ordered")
            while i < len(lines) and lines[i].strip():
                m = re.match(r"^(- \[ \] |- |\d+\. )(.*)$", lines[i])
                if m:
                    items.append(m.group(2).strip())
                elif items:
                    items[-1] += " " + lines[i].strip()
                i += 1
            blocks.append((kind, items))
        else:
            para = []
            while i < len(lines) and lines[i].strip() and not lines[i].startswith(
                    ("|", "#", "- ", "![")):
                para.append(lines[i].strip())
                i += 1
            blocks.append(("para", " ".join(para)))
    return blocks


# ── FLOWABLES ─────────────────────────────────────────────────────────────────
def _is_number(cell: str) -> bool:
    return bool(re.fullmatch(r"[\[\]\d.,%+–−\s×e-]*\d[\[\]\d.,%+–−\s×e-]*", cell))


def table_flowable(rows: list[list[str]], st: dict[str, ParagraphStyle]) -> Table:
    """A house-style table: bold header on surface, no vertical rules."""
    ncol = max(len(r) for r in rows)
    rows = [r + [""] * (ncol - len(r)) for r in rows]
    numeric = [
        all(_is_number(r[c]) for r in rows[1:] if r[c]) and any(r[c] for r in rows[1:])
        for c in range(ncol)
    ]
    data = [[Paragraph(inline(c, TABLE_FONT - 0.4), st["cellhead"]) for c in rows[0]]]
    for row in rows[1:]:
        data.append([
            Paragraph(inline(c, TABLE_FONT - 0.4),
                      st["cellnum"] if numeric[j] else st["cell"])
            for j, c in enumerate(row)
        ])

    pad = 10
    mins, prefs = [], []
    for c in range(ncol):
        words = [(w, "`" in w) for r in rows for w in r[c].split()] or [("", False)]
        mins.append(pad + max(                      # code spans are set in wider Courier
            stringWidth(w.strip("`"), "Courier" if code else "Times-Roman",
                        TABLE_FONT - 0.4 if code else TABLE_FONT)
            for w, code in words))
        mins[c] = max(mins[c], stringWidth(rows[0][c], "Helvetica-Bold", TABLE_FONT) + pad)
        prefs.append(max(stringWidth(r[c], "Times-Roman", TABLE_FONT) for r in rows) + pad)
    slack = BODY_W - sum(mins)
    if slack <= 0:                                # headers alone overflow: scale down
        widths = [m * BODY_W / sum(mins) for m in mins]
    else:
        extra = [max(p - m, 0) for m, p in zip(mins, prefs)]
        pool = sum(extra) or 1
        widths = [m + slack * e / pool for m, e in zip(mins, extra)]

    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), SURFACE),
        ("LINEABOVE", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 0), (-1, 0), 0.9, INK),
        ("LINEBELOW", (0, 1), (-1, -2), 0.25, LINE),
        ("LINEBELOW", (0, -1), (-1, -1), 0.9, INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def image_flowable(src: str, alt: str, st: dict[str, ParagraphStyle]) -> list:
    """A figure scaled to the text column, with its alt text as the caption."""
    path = (MD_PATH.parent / src).resolve()
    iw, ih = ImageReader(str(path)).getSize()
    width = BODY_W
    img = Image(str(path), width=width, height=width * ih / iw)
    img.hAlign = "CENTER"
    return [Spacer(1, 4), img, Paragraph(inline(alt), st["caption"])]


def story_from(blocks: list[tuple[str, object]], st: dict[str, ParagraphStyle]) -> list:
    """Numbered sections in reading order; the first paragraph is the abstract."""
    story: list = []
    section = 0
    for kind, payload in blocks:
        if kind == "h1":
            section += 1
            story.append(Paragraph(f"{section}&nbsp;&nbsp;{inline(str(payload))}", st["h1"]))
        elif kind == "para":
            story.append(Paragraph(inline(str(payload)), st["body"]))
        elif kind == "table":
            story.append(Spacer(1, 2))
            story.append(table_flowable(payload, st))  # type: ignore[arg-type]
            story.append(Spacer(1, 10))
        elif kind == "image":
            src, alt = payload  # type: ignore[misc]
            story.extend(image_flowable(src, alt, st))
        elif kind in ("bullet", "check", "ordered"):
            for n, item in enumerate(payload, 1):  # type: ignore[arg-type]
                marker = {"bullet": "•", "check": "[ ]",
                          "ordered": f"{n}."}[kind]
                style = st["task"] if kind == "check" else st["bullet"]
                story.append(Paragraph(inline(item), style, bulletText=marker))
            story.append(Spacer(1, 6))
        elif kind == "rule":
            story.append(Spacer(1, 10))
    return story


def cover(abstract: str, st: dict[str, ParagraphStyle]) -> list:
    """Cover page: mark, title, subtitle, project tag, recipient, date, abstract."""
    out: list = [Spacer(1, 26 * mm)]
    if LOGO_PATH.exists():
        lw, lh = ImageReader(str(LOGO_PATH)).getSize()
        logo = Image(str(LOGO_PATH), width=30 * mm, height=30 * mm * lh / lw)
        logo.hAlign = "LEFT"
        out += [logo, Spacer(1, 14 * mm)]
    out += [
        Paragraph(TITLE, st["cover_title"]),
        Paragraph(SUBTITLE, st["cover_sub"]),
        Spacer(1, 10 * mm),
        Paragraph(PROJECT_TAG, st["cover_meta"]),
        Paragraph(f"Prepared for {PREPARED_FOR}", st["cover_meta"]),
        Paragraph(COVER_DATE, st["cover_meta"]),
        Spacer(1, 12 * mm),
        Paragraph(inline(abstract), st["abstract"]),
        PageBreak(),
    ]
    return out


# ── PAGE FURNITURE ────────────────────────────────────────────────────────────
def blank_page(canvas, doc) -> None:
    """The cover carries no header, footer or rule."""


def furniture(canvas, doc) -> None:
    """Running head and foot on every page after the cover."""
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SOFT)
    canvas.drawString(MARGIN, PAGE_H - MARGIN + 6, RUNNING_HEAD)
    canvas.drawRightString(PAGE_W - MARGIN, PAGE_H - MARGIN + 6, COVER_DATE)
    canvas.setStrokeColor(LINE)
    canvas.setLineWidth(0.5)
    canvas.line(MARGIN, PAGE_H - MARGIN + 1, PAGE_W - MARGIN, PAGE_H - MARGIN + 1)
    canvas.line(MARGIN, MARGIN - 8, PAGE_W - MARGIN, MARGIN - 8)
    canvas.drawString(MARGIN, MARGIN - 18, PREPARED_FOR)
    canvas.setFillColor(ACCENT)
    canvas.drawRightString(PAGE_W - MARGIN, MARGIN - 18, str(canvas.getPageNumber() - 1))
    canvas.restoreState()


class ReportDoc(SimpleDocTemplate):
    """SimpleDocTemplate that feeds its numbered headings to the contents page."""

    def afterFlowable(self, flowable) -> None:
        if isinstance(flowable, Paragraph) and flowable.style.name == "h1"                 and flowable.getPlainText() != "Contents":
            self.notify("TOCEntry", (0, flowable.getPlainText(), self.page - 1))


# ── BUILD ─────────────────────────────────────────────────────────────────────
def build(md_path: Path, out_pdf: Path, with_toc: bool = True,
          with_cover: bool = True) -> Path:
    """Render the markdown report to a PDF and return the path written."""
    st = _styles()
    blocks = parse(md_path.read_text(encoding="utf-8"))

    first_para = next(i for i, (k, _) in enumerate(blocks) if k == "para")
    abstract = str(blocks.pop(first_para)[1])

    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle(
        "toc1", fontName="Times-Roman", fontSize=10, leading=17, textColor=INK,
        firstLineIndent=0, leftIndent=18, )]
    toc.dotsMinLevel = 0

    story = cover(abstract, st) if with_cover else [
        Paragraph(TITLE, st["doc_title"]), Spacer(1, 2), Paragraph(inline(abstract), st["body"]),
        Spacer(1, 4)]
    if with_toc:                      # a contents page earns its place only in a long report
        story += [Paragraph("Contents", st["h1"]), Spacer(1, 4), toc, PageBreak()]
    story += story_from(blocks, st)

    doc = ReportDoc(
        str(out_pdf), pagesize=A4,
        leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        pageCompression=1,
        title=f"{TITLE} - {SUBTITLE}", author="Aarsh Jain",
        subject=PROJECT_TAG, creator="scripts/make_report_pdf.py",
    )
    if with_toc:
        doc.multiBuild(story, onFirstPage=blank_page, onLaterPages=furniture)
    else:                             # no TOC to settle; multiBuild would loop on the notifies
        doc.build(story, onFirstPage=blank_page if with_cover else furniture,
                  onLaterPages=furniture)
    return out_pdf


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--md", type=Path, default=MD_PATH, help="markdown source")
    ap.add_argument("--out", type=Path, default=OUT_PDF, help="PDF to write")
    ap.add_argument("--title", help="cover title (default: %(default)s)", default=TITLE)
    ap.add_argument("--subtitle", help="cover subtitle", default=SUBTITLE)
    ap.add_argument("--tag", help="one-line project tag on the cover", default=PROJECT_TAG)
    ap.add_argument("--date", help="cover and running-header date", default=COVER_DATE)
    ap.add_argument("--ink", help="body text colour, e.g. #101828 for a darker read")
    ap.add_argument("--no-toc", action="store_true", help="skip the contents page")
    ap.add_argument("--head", help="running header (default: title . subtitle)")
    ap.add_argument("--no-cover", action="store_true", help="plain document, no cover page")
    args = ap.parse_args()
    # keep the default header for the unaltered cover, so the long report renders as before
    head = args.head or (RUNNING_HEAD if args.title == TITLE and args.subtitle == SUBTITLE
                         else f"{args.title} \u00b7 {args.subtitle}")
    globals().update(TITLE=args.title, SUBTITLE=args.subtitle,
                     PROJECT_TAG=args.tag, COVER_DATE=args.date, RUNNING_HEAD=head)
    if args.ink:                      # darken body, headings and the softer greys with it
        globals().update(INK=HexColor(args.ink), SOFT=HexColor(args.ink))
    if not args.md.exists():
        print(f"missing source: {args.md}")
        return 1
    out = build(args.md, args.out, with_toc=not args.no_toc, with_cover=not args.no_cover)
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

# ==============================================================================
# END OF FILE: make_report_pdf.py
# ==============================================================================
# SUMMARY:
#   Renders DOCS/PROJECT_REPORT.md as a Parikalp-branded PDF: cover with the
#   abstract, dot-leader contents, numbered sections, house-style tables.
#
# USAGE EXAMPLE:
#   $ python scripts/make_report_pdf.py
#   $ python scripts/make_report_pdf.py --md DOCS/OTHER.md --out DOCS/other.pdf
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Markdown subset only: headings, paragraphs, pipe tables, bullet /
#         ordered / task lists, images. Nested lists and fenced code are ignored.
#   - [ ] Column widths are heuristic (longest cell), not measured text width.
#
# CHANGELOG:
#   2026-12-06  Initial implementation
#   2026-12-18  --title/--subtitle/--tag/--date, so a second document can reuse it
#   2026-12-18  --ink and --no-toc, for a short, darker-set note
#   2026-12-18  --no-cover, for a plain note with no cover page
# ==============================================================================
