"""
================================================================================
FILE: make_guide.py
================================================================================
PURPOSE:
    Build CADFinder_Install_Guide_<version>.pdf: the Parikalp-branded installation and
    getting-started guide handed to whoever receives the installer. Every page
    carries the logo and company name; screenshots of the real installer and
    the real app are annotated with numbered callouts; the last page is support
    contact details.

INPUTS:
    - guide_assets/*.png : screenshots captured from the installer and the app,
      plus logo.png (the transparent Parikalp mark).

OUTPUTS:
    - CADFinder_Install_Guide_<version>.pdf next to this script; guides of
      earlier versions are left alone.

DEPENDENCIES:
    stdlib      : dataclasses, pathlib
    third-party : reportlab>=4
    internal    : (none)

AUTHOR: Aarsh Jain
LAST MODIFIED: 2026-12-31
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from reportlab.lib.colors import HexColor, Color
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen import canvas

# ── PATH VARIABLES ────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
ASSETS = HERE / "guide_assets"
RELEASE = "1.5.0"                     # the release this guide describes
OUT_PDF = HERE / f"CADFinder_Install_Guide_{RELEASE}.pdf"

# ── CONSTANTS ─────────────────────────────────────────────────────────────────
MM = 72.0 / 25.4                      # [pt/mm] reportlab works in points
PAGE_W, PAGE_H = A4
MARGIN = 18 * MM
INK = HexColor("#1F2E4D")             # the logo navy
SOFT = HexColor("#5A6680")
ACCENT = HexColor("#B44A15")          # the logo's orange seed, darkened for contrast
GOOD = HexColor("#2C6649")
SURFACE = HexColor("#F6F4EF")
LINE = HexColor("#D8D2C6")
PANEL = HexColor("#FFFFFF")

TITLE = "CADFinder"
SUBTITLE = "Installation & Getting Started"
COMPANY = "Parikalp Solutions Pvt Ltd"
VERSION = f"Version {RELEASE}"
SETUP = f"CADFinder_Setup_{RELEASE}.exe"   # the file the reader is told to run
WEBSITE = "parikalp.com"

BODY = "Helvetica"
BOLD = "Helvetica-Bold"

RULE_GAP = 5.0 * MM        # [pt] logo bottom to the header rule
HEAD_GAP = 11.0 * MM       # [pt] rule to the page heading's baseline
AFTER_HEAD = 11.0 * MM     # [pt] heading baseline to the first line of body text


@dataclass
class Callout:
    """A numbered marker drawn over a screenshot, positioned in fractions of it."""
    n: int
    fx: float          # [-] 0..1 across the image
    fy: float          # [-] 0..1 down the image
    text: str


# ── HELPER / UTILITY FUNCTIONS ────────────────────────────────────────────────
def wrap(c: canvas.Canvas, text: str, font: str, size: float, width: float) -> list[str]:
    """Split text into lines that fit within width [pt]."""
    out, line = [], ""
    for word in text.split():
        trial = f"{line} {word}".strip()
        if stringWidth(trial, font, size) <= width:
            line = trial
        else:
            if line:
                out.append(line)
            line = word
    if line:
        out.append(line)
    return out


def para(c: canvas.Canvas, text: str, x: float, y: float, width: float,
         size: float = 10.5, leading: float = 5.0, font: str = BODY,
         color: Color = INK) -> float:
    """Draw wrapped text; return the y of the next free line."""
    c.setFont(font, size)
    c.setFillColor(color)
    for line in wrap(c, text, font, size, width):
        c.drawString(x, y, line)
        y -= size + leading
    return y


def image_box(c: canvas.Canvas, path: Path, x: float, y_top: float, width: float,
              callouts: list[Callout] | None = None, border: bool = True) -> float:
    """
    Place a screenshot scaled to width, its top edge at y_top, and draw any
    numbered callouts over it. Returns the y of its bottom edge.
    """
    img = ImageReader(str(path))
    iw, ih = img.getSize()
    height = width * ih / iw
    y = y_top - height
    if border:
        c.setFillColor(PANEL)
        c.setStrokeColor(LINE)
        c.setLineWidth(0.6)
        c.roundRect(x - 1.2, y - 1.2, width + 2.4, height + 2.4, 2.5, stroke=1, fill=1)
    c.drawImage(img, x, y, width, height, mask="auto")
    for co in callouts or []:
        cx = x + co.fx * width
        cy = y + (1 - co.fy) * height
        r = 4.6 * MM / 2
        c.setFillColor(ACCENT)
        c.setStrokeColor(HexColor("#FFFFFF"))
        c.setLineWidth(1.4)
        c.circle(cx, cy, r, stroke=1, fill=1)
        c.setFillColor(HexColor("#FFFFFF"))
        c.setFont(BOLD, 8)
        c.drawCentredString(cx, cy - 2.8, str(co.n))
    return y


def legend(c: canvas.Canvas, callouts: list[Callout], x: float, y: float, width: float) -> float:
    """List the callouts under their screenshot."""
    for co in callouts:
        c.setFillColor(ACCENT)
        c.circle(x + 2.0 * MM, y + 3.0, 2.3 * MM, stroke=0, fill=1)
        c.setFillColor(HexColor("#FFFFFF"))
        c.setFont(BOLD, 7.5)
        c.drawCentredString(x + 2.0 * MM, y + 1.0, str(co.n))
        y = para(c, co.text, x + 6.5 * MM, y, width - 6.5 * MM, size=9.5, leading=3.2, color=SOFT)
        y -= 2.0 * MM
    return y


def chrome(c: canvas.Canvas, page: int, heading: str = "") -> float:
    """Logo, company name and page number on every content page; returns the content top y."""
    c.setFillColor(SURFACE)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)

    top = PAGE_H - MARGIN
    logo = ImageReader(str(ASSETS / "logo.png"))
    lw, lh = logo.getSize()
    h = 13 * MM
    w = h * lw / lh
    c.drawImage(logo, MARGIN, top - h, w, h, mask="auto")

    # the two text lines sit centred against the logo rather than hugging the page top
    mid = top - h / 2
    c.setFillColor(INK)
    c.setFont(BOLD, 13)
    c.drawString(MARGIN + w + 4 * MM, mid + 1.0 * MM, TITLE)
    c.setFont(BODY, 8.5)
    c.setFillColor(SOFT)
    c.drawString(MARGIN + w + 4 * MM, mid - 3.4 * MM, COMPANY)

    c.setFont(BODY, 8.5)
    c.drawRightString(PAGE_W - MARGIN, mid + 1.0 * MM, SUBTITLE)
    c.drawRightString(PAGE_W - MARGIN, mid - 3.4 * MM, VERSION)

    c.setStrokeColor(LINE)
    c.setLineWidth(0.8)
    c.line(MARGIN, top - h - RULE_GAP, PAGE_W - MARGIN, top - h - RULE_GAP)

    c.setFont(BODY, 8)
    c.setFillColor(SOFT)
    c.drawString(MARGIN, MARGIN - 6 * MM, f"{COMPANY}  ·  {WEBSITE}")
    c.drawRightString(PAGE_W - MARGIN, MARGIN - 6 * MM, str(page))

    y = top - h - RULE_GAP - HEAD_GAP
    if heading:
        c.setFont(BOLD, 17)
        c.setFillColor(INK)
        c.drawString(MARGIN, y, heading)
        y -= AFTER_HEAD
    return y


def note(c: canvas.Canvas, title: str, text: str, x: float, y_top: float, width: float,
         color: Color = ACCENT) -> float:
    """A tinted box for a warning or an aside. Returns its bottom y."""
    lines = wrap(c, text, BODY, 9.5, width - 10 * MM)
    height = 8 * MM + len(lines) * 12.7
    y = y_top - height
    c.setFillColor(HexColor("#FFFFFF"))
    c.setStrokeColor(color)
    c.setLineWidth(0.9)
    c.roundRect(x, y, width, height, 2.5, stroke=1, fill=1)
    c.setFillColor(color)
    c.rect(x, y, 1.6 * MM, height, stroke=0, fill=1)
    ty = y_top - 5.2 * MM
    c.setFont(BOLD, 9.5)
    c.setFillColor(color)
    c.drawString(x + 5 * MM, ty, title)
    ty -= 12.7
    c.setFont(BODY, 9.5)
    c.setFillColor(INK)
    for line in lines:
        c.drawString(x + 5 * MM, ty, line)
        ty -= 12.7
    return y


def table(c: canvas.Canvas, rows: list[tuple[str, str, str]], x: float, y_top: float,
          width: float, headers: tuple[str, str, str]) -> float:
    """Small three-column table. Returns the y of its bottom edge."""
    cols = [width * 0.22, width * 0.26, width * 0.52]
    rh = 7.8 * MM

    c.setFillColor(SOFT)
    c.setFont(BOLD, 8.5)
    cx = x
    for head, w in zip(headers, cols):
        c.drawString(cx + 2 * MM, y_top - 4.6 * MM, head)
        cx += w
    rule = y_top - 6.8 * MM
    c.setStrokeColor(LINE)
    c.setLineWidth(0.7)
    c.line(x, rule, x + width, rule)

    for i, row in enumerate(rows):
        row_top = rule - i * rh
        if i % 2 == 0:                                   # stripe first, text over it
            c.setFillColor(PANEL)
            c.rect(x, row_top - rh, width, rh, stroke=0, fill=1)
        cx = x
        for j, (cell, w) in enumerate(zip(row, cols)):
            c.setFillColor(INK if j == 0 else SOFT)
            c.setFont(BOLD if j == 0 else BODY, 9)
            c.drawString(cx + 2 * MM, row_top - rh + 2.7 * MM, cell)
            cx += w
    return rule - len(rows) * rh


# ── CORE CLASSES / MAIN FUNCTIONS ─────────────────────────────────────────────
def cover(c: canvas.Canvas) -> None:
    """Page 1: the big mark, the title, who it is from."""
    c.setFillColor(INK)
    c.rect(0, 0, PAGE_W, PAGE_H, stroke=0, fill=1)
    c.setFillColor(HexColor("#FFFFFF"))
    c.rect(0, 0, PAGE_W, PAGE_H * 0.46, stroke=0, fill=1)
    c.setFillColor(SURFACE)
    c.rect(0, 0, PAGE_W, PAGE_H * 0.46, stroke=0, fill=1)

    logo = ImageReader(str(ASSETS / "logo_light.png"))   # ivory: the cover band is navy
    lw, lh = logo.getSize()
    h = 72 * MM
    w = h * lw / lh
    c.drawImage(logo, (PAGE_W - w) / 2, PAGE_H * 0.46 + 26 * MM, w, h, mask="auto")

    c.setFillColor(HexColor("#F7F3EA"))
    c.setFont(BOLD, 15)
    c.drawCentredString(PAGE_W / 2, PAGE_H * 0.46 + 14 * MM, COMPANY.upper())

    y = PAGE_H * 0.46 - 22 * MM
    c.setFillColor(INK)
    c.setFont(BOLD, 44)
    c.drawCentredString(PAGE_W / 2, y, TITLE)
    y -= 11 * MM
    c.setFont(BODY, 15)
    c.setFillColor(SOFT)
    c.drawCentredString(PAGE_W / 2, y, "CAD part search")

    y -= 18 * MM
    c.setStrokeColor(ACCENT)
    c.setLineWidth(2)
    c.line(PAGE_W / 2 - 18 * MM, y, PAGE_W / 2 + 18 * MM, y)

    y -= 14 * MM
    c.setFont(BOLD, 19)
    c.setFillColor(INK)
    c.drawCentredString(PAGE_W / 2, y, "Installation & Getting Started Guide")
    y -= 9 * MM
    c.setFont(BODY, 11)
    c.setFillColor(SOFT)
    c.drawCentredString(PAGE_W / 2, y, f"{VERSION}   ·   Windows 10 and 11, 64-bit")

    c.setFont(BODY, 9.5)
    c.drawCentredString(PAGE_W / 2, MARGIN, f"{COMPANY}   ·   {WEBSITE}")
    c.showPage()


def page_before(c: canvas.Canvas) -> None:
    """Page 2: what you received and what you need."""
    y = chrome(c, 2, "Before you start")
    w = PAGE_W - 2 * MARGIN
    y = para(c, "CADFinder finds the CAD parts in a folder that look like the part you give it, and tells "
                "you what is alike and what is different. This guide takes you from the file "
                "you were sent to your first search.", MARGIN, y, w, size=11, leading=5.5)
    y -= 8 * MM

    c.setFont(BOLD, 12)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "What you received")
    y -= 7 * MM
    setup_file = HERE / SETUP
    size = f" (about {round((setup_file).stat().st_size / 1e6)} MB)" if setup_file.exists() else ""
    y = para(c, f"One file: {SETUP}{size}. Everything CADFinder needs is inside it. "
                "You do not need Python, CUDA, a licence key or an internet connection.",
             MARGIN, y, w, size=10.5)
    y -= 7 * MM

    c.setFont(BOLD, 12)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "What your computer needs")
    y -= 7 * MM
    for item in ("Windows 10 or Windows 11, 64-bit.",
                 "About 500 MB of free disk space for the program, plus room for the measurements it saves.",
                 "8 GB of RAM or more. CADFinder uses as many processor cores as comfortably fit in memory.",
                 "No administrator password, if you install it for yourself only."):
        c.setFillColor(GOOD)
        c.circle(MARGIN + 1.6 * MM, y + 3.2, 1.5 * MM, stroke=0, fill=1)
        y = para(c, item, MARGIN + 6 * MM, y, w - 6 * MM, size=10.5)
        y -= 2.2 * MM
    y -= 5 * MM

    y = note(c, "Windows may warn you the first time",
             "CADFinder is not yet signed with a paid certificate, so Windows SmartScreen may show "
             "\"Windows protected your PC\". Click More info, then Run anyway. This is expected and "
             "the next page explains it.", MARGIN, y, w)
    y -= 8 * MM

    y = note(c, "Your STL files are never changed",
             "CADFinder only reads the folders you point it at. It keeps its measurements, history "
             "and logs in your own user folder, and the uninstaller leaves them in place.",
             MARGIN, y, w, color=GOOD)
    y -= 8 * MM
    note(c, "If you already have CADFinder",
         "Close it, then run the new setup file. It replaces the old version. Your libraries and "
         "search history stay, and libraries built with 1.4.0 open as they are.",
         MARGIN, y, w, color=GOOD)
    c.showPage()


def page_install_a(c: canvas.Canvas) -> None:
    """Page 3: install, steps 1 to 3."""
    y = chrome(c, 3, "Installing CADFinder")
    w = PAGE_W - 2 * MARGIN
    half = (w - 8 * MM) / 2

    y = para(c, f"Double-click {SETUP} and follow the wizard. It takes under a minute. "
                "The very first launch afterwards can take a minute or two while Windows checks the "
                "program; after that it opens in a few seconds.",
             MARGIN, y, w, size=11, leading=5.5)
    y -= 6 * MM

    c.setFont(BOLD, 11.5)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "Step 1   Choose who it is for")
    y -= 6 * MM
    co1 = [Callout(1, 0.045, 0.55, "Install for me only: no administrator password needed. Choose this "
                                  "unless several people share this computer."),
           Callout(2, 0.045, 0.73, "Install for all users: puts CADFinder in Program Files and needs an "
                                  "administrator password.")]
    bottom = image_box(c, ASSETS / "install_1_mode.png", MARGIN, y, half, co1)
    ly = legend(c, co1, MARGIN + half + 8 * MM, y - 2 * MM, half)
    y = min(bottom, ly) - 8 * MM

    c.setFont(BOLD, 11.5)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "Step 2   Welcome, then where to put it")
    y -= 6 * MM
    b1 = image_box(c, ASSETS / "install_2_welcome.png", MARGIN, y, half)
    b2 = image_box(c, ASSETS / "install_3_folder.png", MARGIN + half + 8 * MM, y, half)
    y = min(b1, b2) - 5 * MM
    y = para(c, "Click Next on the welcome page. The next page offers a folder; the default is fine. "
                "Click Next again.", MARGIN, y, w, size=10)
    y -= 9 * MM
    note(c, "Before the wizard appears",
         "If Windows shows a blue \"Windows protected your PC\" box instead, click More info and then "
         "Run anyway. Windows shows this for any program it has not seen before; it is not a sign "
         "that anything is wrong with the file.", MARGIN, y, w)
    c.showPage()


def page_install_b(c: canvas.Canvas) -> None:
    """Page 4: install, steps 4 to 6."""
    y = chrome(c, 4, "Installing CADFinder, continued")
    w = PAGE_W - 2 * MARGIN
    half = (w - 8 * MM) / 2

    c.setFont(BOLD, 11.5)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "Step 3   Desktop shortcut, then install")
    y -= 6 * MM
    b1 = image_box(c, ASSETS / "install_4_shortcut.png", MARGIN, y, half)
    b2 = image_box(c, ASSETS / "install_5_ready.png", MARGIN + half + 8 * MM, y, half)
    y = min(b1, b2) - 5 * MM
    y = para(c, "Tick Create a desktop shortcut if you want one, click Next, then Install.",
             MARGIN, y, w, size=10)
    y -= 8 * MM

    c.setFont(BOLD, 11.5)
    c.setFillColor(INK)
    c.drawString(MARGIN, y, "Step 4   Wait, then finish")
    y -= 6 * MM
    b1 = image_box(c, ASSETS / "install_6_finish.png", MARGIN, y, half)
    ly = para(c, "Copying takes about half a minute. Leave Launch CADFinder ticked and click Finish.",
              MARGIN + half + 8 * MM, y - 3 * MM, half, size=10)
    y = min(b1, ly) - 10 * MM

    y = note(c, "Where to find it later",
             "CADFinder is in the Start menu and in Windows search: press the Windows key and type "
             "CADFinder. To remove it, use Settings, Apps, Installed apps, and look for CADFinder by "
             f"{COMPANY}.", MARGIN, y, w, color=GOOD)
    c.showPage()


def page_first_run(c: canvas.Canvas) -> None:
    """Page 5: point it at a folder."""
    y = chrome(c, 5, "Step 1 of 3:  Add your folder of parts")
    w = PAGE_W - 2 * MARGIN
    y = para(c, "A library in CADFinder is simply a folder of STL files. Open Libraries and click Choose "
                "a folder on the Add a library card. Folders inside it are included.",
             MARGIN, y, w, size=11, leading=5.5)
    y -= 6 * MM
    co = [Callout(1, 0.395, 0.04, "The pages of the app."),
          Callout(2, 0.735, 0.655, "Choose a folder starts a new library. Your files are only read, never "
                                   "moved or changed."),
          Callout(3, 0.035, 0.40, "Each library has a card. Click it to search in that library, or drop a "
                                  "part straight onto it."),
          Callout(4, 0.365, 0.82, "The levels built so far. Click the orange text to add a more exact one."),
          Callout(5, 0.90, 0.075, "Light or dark colours. CADFinder remembers your choice.")]
    bottom = image_box(c, ASSETS / "app_libraries.png", MARGIN, y, w, co)
    y = legend(c, co, MARGIN, bottom - 7 * MM, w)
    y -= 4 * MM
    note(c, "You can add as many folders as you like",
         "Each library keeps its own measurements, so one you have built stays ready while you add "
         "another. Remove deletes only those measurements; the STL folder on disk is untouched.",
         MARGIN, y, w, color=GOOD)
    c.showPage()


def page_levels(c: canvas.Canvas) -> None:
    """Page 6: build the library, and what the levels mean."""
    y = chrome(c, 6, "Step 2 of 3:  Build the library")
    w = PAGE_W - 2 * MARGIN
    y = para(c, "CADFinder measures every part once and remembers the result, so searches are quick "
                "afterwards. Pick how exact it should be, then click Build. Balanced suits most "
                "libraries.", MARGIN, y, w, size=11, leading=5.5)
    y -= 6 * MM
    co = [Callout(1, 0.305, 0.328, "The folder, and how many STL files are in it."),
          Callout(2, 0.035, 0.495, "The four levels. Each one measures everything the one above it does, "
                                   "and more."),
          Callout(3, 0.805, 0.457, "How often the right part came first in our test of 1,771 parts."),
          Callout(4, 0.905, 0.457, "How long the first build should take for this folder on this computer."),
          Callout(5, 0.24, 0.94, "Build starts the work.")]
    bottom = image_box(c, ASSETS / "app_add.png", MARGIN, y, w, co)
    y = legend(c, co, MARGIN, bottom - 7 * MM, w)
    y -= 4 * MM
    note(c, "You do not have to wait for the whole build",
         "Fast is built first, and you can search as soon as it is ready while the higher levels carry on. "
         "Stop keeps everything measured so far, and Carry on continues from there. A second library "
         "waits its turn.", MARGIN, y, w, color=GOOD)
    c.showPage()


def page_search(c: canvas.Canvas) -> None:
    """Page 7: search and read the result."""
    y = chrome(c, 7, "Step 3 of 3:  Search for a part")
    w = PAGE_W - 2 * MARGIN
    y = para(c, "Open Search and drop an STL file on the page, or click Choose a file. The search starts by "
                "itself and the closest parts come first.", MARGIN, y, w, size=11, leading=5.5)
    y -= 6 * MM
    co = [Callout(1, 0.205, 0.125, "Your part. Search with another part starts again."),
          Callout(2, 0.012, 0.43, "The matches, closest first. Click one to compare it."),
          Callout(3, 0.66, 0.33, "Your part above, the match below. Drag to turn both, scroll to zoom."),
          Callout(4, 0.985, 0.345, "What is alike and what is different. Click a name to read what it means."),
          Callout(5, 0.855, 0.89, "Compare sizes opens the drawing on the next page. Show in folder finds "
                                 "the file on your disk.")]
    bottom = image_box(c, ASSETS / "app_results.png", MARGIN, y, w, co)
    y = legend(c, co, MARGIN, bottom - 7 * MM, w)
    y -= 4 * MM
    note(c, "Reading a score",
         "1.000 with \"The same file\" means the file itself is in the library. Otherwise the order matters "
         "more than the number. Size is not part of the score, so a larger copy of the same shape can "
         "score high: check the sizes before you reuse a part.", MARGIN, y, w)
    c.showPage()


def page_more(c: canvas.Canvas) -> None:
    """Page 8: the drawing, batch search and the measure cards."""
    y = chrome(c, 8, "Comparing sizes, and searching many parts")
    w = PAGE_W - 2 * MARGIN
    half = (w - 8 * MM) / 2
    blocks = [
        ("Compare sizes", "app_drawing.png",
         "Click Compare sizes, or Drawing under the parts. Both parts are turned the same way and drawn at "
         "one scale from the top, front and side. The table lists each size on your part, on the match, "
         "and the difference. STL files do not store units, so sizes are read as millimetres."),
        ("Search many parts", "app_batch.png",
         "Drop several STL files or a folder on the Search page, or click Search many parts. Each part gets "
         "its own matches and reasons. Export CSV saves a table for Excel, and Print or save PDF makes "
         "a report."),
        ("What the measures mean", "app_help.png",
         "Help has a card for each of the 13 things CADFinder measures: two parts it tells apart, why it "
         "exists, and what it cannot see. Click a card to turn it over. Read this when a result "
         "surprises you."),
    ]
    for title, shot, text in blocks:
        c.setFont(BOLD, 11.5)
        c.setFillColor(INK)
        c.drawString(MARGIN, y, title)
        y -= 5 * MM
        bottom = image_box(c, ASSETS / shot, MARGIN, y, half)
        ly = para(c, text, MARGIN + half + 8 * MM, y - 3 * MM, half, size=10)
        y = min(bottom, ly) - 10 * MM
    c.showPage()


def page_trouble(c: canvas.Canvas) -> None:
    """Page 9: the things people actually hit."""
    y = chrome(c, 9, "If something goes wrong")
    w = PAGE_W - 2 * MARGIN
    items = [
        ("Windows says \"Windows protected your PC\"",
         "Click More info, then Run anyway. CADFinder is not signed with a paid certificate yet, so "
         "Windows has no reputation record for it. The file you were sent is the whole program."),
        ("The first launch takes a minute or two",
         "Windows checks a program it has never seen before, and CADFinder is a large one. "
         "Nothing is wrong; later launches take a few seconds."),
        ("The window is blank, or nothing opens",
         "CADFinder draws its window with Microsoft WebView2, which Windows 11 and most Windows 10 "
         "machines already have. Without it, CADFinder opens in your default web browser instead and "
         "works exactly the same."),
        ("Some parts were not measured",
         "Some STL files cannot be measured, usually because the mesh is broken. The library's card says how "
         "many; click it to see which ones and why. Everything else can still be searched."),
        ("You added or removed files in the folder",
         "CADFinder tells you when you open the library. Click Update and only the new parts are measured."),
        ("This folder has moved",
         "The drive is not connected, or the folder was moved or renamed. Reconnect the drive, or click Find "
         "the folder and choose where it is now. Nothing is measured again."),
        ("The disk is full",
         "Free some space and click Carry on. At most the last 200 parts are measured again."),
        ("Nothing close was found",
         "No part in the library looks like yours. Try another library, or click Show it anyway."),
        ("Where are my libraries and history kept?",
         "In your own user folder, under AppData, Local, CADFinder. Uninstalling CADFinder leaves them "
         "there, so reinstalling keeps them."),
    ]
    for title, text in items:
        c.setFont(BOLD, 10.5)
        c.setFillColor(INK)
        c.drawString(MARGIN, y, title)
        y -= 5.6 * MM
        y = para(c, text, MARGIN, y, w, size=9.8, leading=3.4, color=SOFT)
        y -= 5.5 * MM
    c.showPage()


def page_support(c: canvas.Canvas) -> None:
    """Page 10: who to contact."""
    y = chrome(c, 10, "Support")
    w = PAGE_W - 2 * MARGIN
    y = para(c, "If CADFinder gets a part wrong, misses something it should have found, or you need a "
                "feature it does not have, please get in touch. Telling us which parts were involved "
                "helps most.", MARGIN, y, w, size=11, leading=5.5)
    y -= 10 * MM

    card_h = 62 * MM
    c.setFillColor(PANEL)
    c.setStrokeColor(LINE)
    c.setLineWidth(0.9)
    c.roundRect(MARGIN, y - card_h, w, card_h, 3 * MM, stroke=1, fill=1)

    mark = ImageReader(str(ASSETS / "logo.png"))
    h = 38 * MM
    px = MARGIN + 11 * MM
    py = y - card_h + (card_h - h) / 2
    c.drawImage(mark, px, py, h, h, mask="auto", preserveAspectRatio=True, anchor="c")

    tx = px + h + 12 * MM
    ty = y - 16 * MM
    c.setFillColor(INK)
    c.setFont(BOLD, 17)
    c.drawString(tx, ty, COMPANY)
    ty -= 7 * MM
    c.setFont(BODY, 10.5)
    c.setFillColor(SOFT)
    c.drawString(tx, ty, "We answer every message about CADFinder.")
    ty -= 12 * MM

    for label, value in (("Email", "support@parikalp.com"),
                         ("Website", WEBSITE)):
        if label:
            c.setFont(BOLD, 9.5)
            c.setFillColor(SOFT)
            c.drawString(tx, ty, label)
        c.setFont(BODY, 10.5)
        c.setFillColor(INK)
        c.drawString(tx + 20 * MM, ty, value)
        ty -= 6.2 * MM

    y -= card_h + 12 * MM
    y = para(c, "The same details are at the bottom of the Help page inside the app.",
             MARGIN, y, w, size=10.5, color=SOFT)
    y -= 6 * MM
    image_box(c, ASSETS / "app_contact.png", MARGIN, y, w * 0.62)

    c.showPage()


def build(path: Path = OUT_PDF) -> Path:
    """Write the whole guide."""
    import re as _re
    needed = sorted(set(_re.findall(r'"([a-z0-9_]+\.png)"', HERE.joinpath("make_guide.py").read_text(encoding="utf-8"))))
    missing = [n for n in needed if not (ASSETS / n).is_file()]
    if missing:
        print(f"guide_assets is missing {missing}: those panels are skipped")
    c = canvas.Canvas(str(path), pagesize=A4)
    c.setTitle(f"{TITLE} {SUBTITLE}")
    c.setAuthor(COMPANY)
    c.setSubject(f"How to install and start using {TITLE}")
    cover(c)
    page_before(c)
    page_install_a(c)
    page_install_b(c)
    page_first_run(c)
    page_levels(c)
    page_search(c)
    page_more(c)
    page_trouble(c)
    page_support(c)
    c.save()
    return path


if __name__ == "__main__":
    p = build()
    print(f"{p.name}: {p.stat().st_size // 1024} KB")

# ==============================================================================
# END OF FILE: make_guide.py
# ==============================================================================
# SUMMARY:
#   Builds the branded CADFinder installation and getting-started PDF from the
#   screenshots in guide_assets/.
#
# USAGE EXAMPLE:
#   $ python 00_exe_app/03_exe/make_guide.py
#
# KNOWN LIMITATIONS / TODO:
#   - [ ] Installer pictures: compile installer.iss under another AppId with
#         DisableDirPage=no and a neutral /DIR, or an installed CADFinder hides
#         the first pages and the user name shows. Install nothing.
#   - [ ] Callout positions are fractions of each screenshot, so re-shooting a
#         screen with a different layout means nudging them.
#
# CHANGELOG:
#   2026-11-27  Initial implementation
#   2026-12-31  1.5.0: new screens and wording; one PDF per release
# ==============================================================================
