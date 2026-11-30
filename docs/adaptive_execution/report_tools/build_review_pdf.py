#!/usr/bin/env python3
"""Render a scientific Markdown review with Pandoc AST, ReportLab and mathtext.

No LaTeX engine, network request, package installation or manuscript mutation is
performed. Pandoc is used only as a local Markdown-to-JSON parser. Every math
expression is parsed by Matplotlib; unsupported syntax is an explicit error.

Example:
  python build_review_pdf.py --input Course_Report_Working.md \
    --output output/pdf/Course_Report_Preliminary.pdf \
    --resource-root ../../anticipatory-balance/docs/adaptive_execution \
    --link-base-url https://github.com/OWNER/REPO/blob/COMMIT/docs/adaptive_execution/

The adjacent .render.json records input identity, math source/normalization,
asset hashes, figure sources, table dimensions, page count and layout options.
Render the PDF with pdftoppm and inspect the pages before sharing a final PDF.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

import matplotlib
matplotlib.use("Agg")
import numpy as np
import reportlab
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import MathTextParser
from PIL import Image as PILImage
from reportlab import rl_config
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4, letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate, CondPageBreak, Flowable, Frame, HRFlowable, Image,
    KeepTogether, LongTable, PageBreak, PageTemplate, Paragraph, Spacer,
    TableStyle, XPreformatted,
)

NAVY = colors.HexColor("#17364f")
INK = colors.HexColor("#17242d")
MUTED = colors.HexColor("#51616f")
BLUE = colors.HexColor("#215b82")
PALE = colors.HexColor("#f1f5f8")
RULE = colors.HexColor("#c8d3db")
TRANSLATION = str.maketrans({"\u2010": "-", "\u2011": "-", "\u2012": "-",
                             "\u2013": "-", "\u2014": "-", "\u00a0": " "})


def normalized_text(s: str) -> str:
    return s.translate(TRANSLATION)


def esc(s: str) -> str:
    return html.escape(normalized_text(s), quote=True)


def text_markup(s: str) -> str:
    """Render every text glyph, including symbols absent from the body fonts."""
    serif = pdfmetrics.getFont("ReviewSerif").face.charToGlyph
    sans = pdfmetrics.getFont("ReviewSans-Bold").face.charToGlyph
    fallback = pdfmetrics.getFont("ReviewSymbols").face.charToGlyph
    parts = []
    for char in normalized_text(s):
        if ord(char) in serif and ord(char) in sans:
            parts.append(html.escape(char, quote=True))
        elif ord(char) in fallback:
            parts.append('<font name="ReviewSymbols">' + html.escape(char, quote=True) + '</font>')
        else:
            raise ValueError(f"No embedded local font covers U+{ord(char):04X} {char!r}")
    return "".join(parts)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inline_plain(nodes) -> str:
    out = []
    for n in nodes:
        tag, c = n.get("t"), n.get("c")
        if tag == "Str": out.append(c)
        elif tag in ("Space", "SoftBreak", "LineBreak"): out.append(" ")
        elif tag in ("Strong", "Emph", "SmallCaps", "Strikeout", "Superscript", "Subscript"):
            out.append(inline_plain(c))
        elif tag in ("Link", "Image"): out.append(inline_plain(c[1]))
        elif tag in ("Code", "Math"): out.append(c[1])
        elif tag == "Span": out.append(inline_plain(c[1]))
        elif tag == "Quoted": out.append(inline_plain(c[1]))
        elif tag == "Cite": out.append(inline_plain(c[1]))
    return normalized_text("".join(out))


def block_plain(blocks) -> str:
    return " ".join(inline_plain(b.get("c", [])) for b in blocks
                    if b.get("t") in ("Para", "Plain"))


def register_fonts() -> dict:
    base = Path("/usr/share/fonts/truetype/noto")
    families = {
        "ReviewSerif": (base, "NotoSerif"),
        "ReviewSans": (base, "NotoSans"),
        "ReviewMono": (Path("/usr/share/fonts/truetype/dejavu"), "DejaVuSansMono"),
    }
    font_paths = {}
    for family, (root, stem) in families.items():
        suffixes = {"": "Regular", "-Bold": "Bold", "-Italic": "Italic",
                    "-BoldItalic": "BoldItalic"}
        if family == "ReviewMono":
            suffixes = {"": "", "-Bold": "Bold", "-Italic": "Oblique",
                        "-BoldItalic": "BoldOblique"}
        for face, suffix in suffixes.items():
            p = root / (stem + ("-" + suffix if suffix else "") + ".ttf")
            if not p.is_file():
                raise FileNotFoundError(f"Required local font missing: {p}")
            name = family + face
            pdfmetrics.registerFont(TTFont(name, str(p)))
            font_paths[name] = str(p)
        pdfmetrics.registerFontFamily(family, normal=family, bold=family + "-Bold",
                                      italic=family + "-Italic", boldItalic=family + "-BoldItalic")
    symbol_path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    pdfmetrics.registerFont(TTFont("ReviewSymbols", str(symbol_path)))
    font_paths["ReviewSymbols"] = str(symbol_path)
    return font_paths


def normalize_math(source: str) -> str:
    """Only equivalent TeX syntax changes needed by mathtext; never drop math."""
    value = re.sub(r"\s+", " ", source.strip())
    # TeX permits a single-token font argument; mathtext requires braces.
    value = re.sub(r"\\(mathcal|mathrm|mathbf|mathit|mathsf|mathtt)\s+([A-Za-z])",
                   lambda m: "\\" + m[1] + "{" + m[2] + "}", value)
    # These expressions use paired big parentheses. Adaptive delimiters preserve
    # the exact mathematical content and avoid unsupported mathtext commands.
    value = re.sub(r"\\(?:big|Big|bigg|Bigg)l?\s*\(", r"\\left(", value)
    value = re.sub(r"\\(?:big|Big|bigg|Bigg)r?\s*\)", r"\\right)", value)
    value = re.sub(r"\\(?:big|Big|bigg|Bigg)l?\s*\[", r"\\left[", value)
    value = re.sub(r"\\(?:big|Big|bigg|Bigg)r?\s*\]", r"\\right]", value)
    return value


class MathAssets:
    def __init__(self, path: Path, dpi: int = 450):
        self.path, self.dpi = path, dpi
        path.mkdir(parents=True, exist_ok=True)
        matplotlib.rcParams.update({"mathtext.fontset": "stix", "mathtext.default": "it"})
        self.parser = MathTextParser("agg")
        self.records = []
        self.cache = {}

    def create(self, source: str, font_size: float, display: bool = False):
        key = (source, font_size, display)
        if key in self.cache:
            result = self.cache[key]
            self.records.append(dict(result[4], reused_asset=True))
            return result[:4]
        normalized = normalize_math(source)
        digest = hashlib.sha256(f"{normalized}|{font_size}|{self.dpi}".encode()).hexdigest()[:20]
        dest = self.path / f"math_{digest}.png"
        try:
            parsed = self.parser.parse("$" + normalized + "$", dpi=self.dpi,
                                       prop=FontProperties(size=font_size))
        except Exception as exc:
            raise ValueError(f"Cannot render math without loss: {source!r}\n{exc}") from exc
        alpha = np.asarray(parsed.image, dtype=np.uint8)
        rgba = np.zeros((*alpha.shape, 4), dtype=np.uint8)
        rgba[:, :, :3] = [23, 36, 45]
        rgba[:, :, 3] = alpha
        PILImage.fromarray(rgba).save(dest)
        width = alpha.shape[1] * 72.0 / self.dpi
        height = alpha.shape[0] * 72.0 / self.dpi
        depth = float(parsed.depth) * 72.0 / self.dpi
        record = {"source": source, "normalized": normalized, "display": display,
                  "font_size_pt": font_size, "dpi": self.dpi,
                  "asset": str(dest), "asset_sha256": sha256_file(dest),
                  "width_pt": width, "height_pt": height, "descent_pt": depth}
        self.records.append(record)
        self.cache[key] = (dest, width, height, depth, record)
        return dest, width, height, depth


class ReviewDoc(BaseDocTemplate):
    def __init__(self, *args, running_title, review_label, **kwargs):
        super().__init__(*args, **kwargs)
        self.running_title = running_title
        self.review_label = review_label
        self.page_count = 0
        self.outline = []
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height,
                      leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0,
                      id="body")
        self.addPageTemplates(PageTemplate(id="review", frames=[frame], onPage=self.page_furniture))

    def page_furniture(self, canvas, doc):
        self.page_count = max(self.page_count, doc.page)
        w, h = self.pagesize
        canvas.saveState()
        canvas.setStrokeColor(RULE)
        canvas.setLineWidth(0.5)
        if doc.page > 1:
            canvas.setFont("ReviewSans", 7.6)
            canvas.setFillColor(MUTED)
            canvas.drawString(self.leftMargin, h - 30, self.running_title)
            canvas.line(self.leftMargin, h - 37, w - self.rightMargin, h - 37)
        canvas.line(self.leftMargin, 36, w - self.rightMargin, 36)
        canvas.setFont("ReviewSans", 7.4)
        canvas.setFillColor(MUTED)
        canvas.drawString(self.leftMargin, 23, self.review_label)
        canvas.drawRightString(w - self.rightMargin, 23, f"{doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph) and hasattr(flowable, "outline_level"):
            text = flowable.getPlainText()
            key = getattr(flowable, "outline_key", "heading_" + str(len(self.outline)))
            self.canv.bookmarkPage(key)
            self.canv.addOutlineEntry(text, key, level=flowable.outline_level, closed=False)
            self.outline.append({"title": text, "page": self.page, "level": flowable.outline_level})


class MarkdownReview:
    def __init__(self, args, content_width):
        self.args = args
        self.width = content_width
        self.resource_root = args.resource_root.resolve()
        self.input_dir = args.input.resolve().parent
        self.math = MathAssets(args.output.resolve().parent / "render_assets" / args.output.stem)
        self.tables, self.figures, self.links, self.notes = [], [], [], []
        self.in_references = False
        self.front_matter = True
        self.heading_count = 0
        self.styles = self.make_styles(args.body_size)

    @staticmethod
    def make_styles(size):
        body = ParagraphStyle("Body", fontName="ReviewSerif", fontSize=size,
                              leading=size * 1.36, textColor=INK, alignment=TA_JUSTIFY,
                              spaceAfter=6.8, allowWidows=0, allowOrphans=0,
                              rightIndent=3.5, splitLongWords=True, autoLeading="max")
        styles = {"body": body}
        specs = {
            "title": dict(fontName="ReviewSerif-Bold", fontSize=20, leading=25,
                          textColor=NAVY, alignment=TA_LEFT, spaceAfter=12, keepWithNext=True),
            "h2": dict(fontName="ReviewSans-Bold", fontSize=12, leading=15.5,
                       textColor=NAVY, spaceBefore=12, spaceAfter=7, keepWithNext=True,
                       alignment=TA_LEFT),
            "h3": dict(fontName="ReviewSans-Bold", fontSize=10.4, leading=13.8,
                       textColor=NAVY, spaceBefore=9, spaceAfter=5, keepWithNext=True,
                       alignment=TA_LEFT),
            "h4": dict(fontName="ReviewSans-Bold", fontSize=size, leading=13.2,
                       textColor=NAVY, spaceBefore=8, spaceAfter=4, keepWithNext=True,
                       alignment=TA_LEFT),
            "caption": dict(fontName="ReviewSerif", fontSize=8.6, leading=11.2,
                            textColor=MUTED, spaceBefore=5, spaceAfter=10,
                            alignment=TA_LEFT, allowWidows=1, allowOrphans=1),
            "reference": dict(fontSize=9.0, leading=12.0, spaceAfter=6,
                              alignment=TA_LEFT),
            "front": dict(fontSize=9.3, leading=12.3, spaceAfter=8,
                          alignment=TA_LEFT),
            "quote": dict(fontSize=size - 0.2, leading=13.0, leftIndent=14,
                          borderColor=RULE, borderWidth=0.5, borderPadding=8,
                          backColor=PALE, alignment=TA_LEFT, spaceBefore=5,
                          spaceAfter=8),
            "code": dict(fontName="ReviewMono", fontSize=8.0, leading=10.5,
                         alignment=TA_LEFT, backColor=PALE, borderPadding=7),
        }
        for name, options in specs.items():
            styles[name] = ParagraphStyle(name, parent=body, **options)
        return styles

    def link_target(self, target):
        parsed = urlparse(target)
        if parsed.scheme or target.startswith("#"):
            resolved = target
        elif self.args.link_base_url:
            resolved = urljoin(self.args.link_base_url.rstrip("/") + "/", target)
        else:
            resolved = target
        self.links.append({"source": target, "target": resolved})
        return resolved

    def inline(self, nodes, font_size=None):
        size = font_size or self.args.body_size
        result = []
        for n in nodes:
            tag, c = n.get("t"), n.get("c")
            if tag == "Str": result.append(text_markup(c))
            elif tag in ("Space", "SoftBreak"): result.append(" ")
            elif tag == "LineBreak": result.append("<br/>")
            elif tag in ("Strong", "Emph", "Strikeout", "Superscript", "Subscript"):
                mark = {"Strong": "b", "Emph": "i", "Strikeout": "strike",
                        "Superscript": "super", "Subscript": "sub"}[tag]
                result.append(f"<{mark}>" + self.inline(c, size) + f"</{mark}>")
            elif tag == "SmallCaps": result.append(self.inline(c, size))
            elif tag == "Code":
                result.append(f'<font name="ReviewMono" size="{max(size-1.7, 7.3):.2f}" color="#273d4e">{esc(c[1])}</font>')
            elif tag == "Link":
                target = html.escape(self.link_target(c[2][0]), quote=True)
                result.append(f'<link href="{target}" color="#215b82">{self.inline(c[1], size)}</link>')
            elif tag == "Math":
                is_display = c[0]["t"] == "DisplayMath"
                path, w, h, depth = self.math.create(c[1], size, is_display)
                result.append(f'<img src="{html.escape(str(path), quote=True)}" width="{w:.4f}" height="{h:.4f}" valign="{-depth:.4f}"/>')
            elif tag == "Span":
                result.append(self.inline(c[1], size))
            elif tag == "Quoted":
                quotes = ('“', '”') if c[0]["t"] == "DoubleQuote" else ('‘', '’')
                result.append(quotes[0] + self.inline(c[1], size) + quotes[1])
            elif tag == "Cite": result.append(self.inline(c[1], size))
            elif tag == "Note":
                self.notes.append(c)
                result.append(f"<super>{len(self.notes)}</super>")
            elif tag == "RawInline" and c[0] == "html" and c[1].lower() in ("<br>", "<br/>", "<br />"):
                result.append("<br/>")
            elif tag == "Image":
                raise ValueError("Inline image must be a standalone Markdown figure")
            elif tag == "RawInline" and c[1].strip().startswith("<!--"):
                continue
            else:
                raise ValueError(f"Unsupported inline node {tag}; refusing silent content loss")
        return "".join(result)

    def paragraph(self, nodes, style=None):
        selected = style or self.styles["reference" if self.in_references else "body"]
        # ReportLab's justification can over-advance a mixed text/image line by
        # several points. Ragged-right math paragraphs preserve exact image
        # metrics and readable spacing without touching mathematical content.
        def has_math(items):
            return any(n.get("t") == "Math" or
                       (n.get("t") in ("Strong","Emph","Span","Quoted","Link","Cite") and
                        has_math(n["c"] if n["t"] in ("Strong","Emph") else n["c"][1]))
                       for n in items)
        if selected.alignment == TA_JUSTIFY and has_math(nodes):
            selected = ParagraphStyle("math_paragraph",parent=selected,alignment=TA_LEFT)
        return Paragraph(self.inline(nodes, selected.fontSize), selected)

    def display_math(self, source):
        path, width, height, _ = self.math.create(source, 12.0, True)
        scale = min(1.0, self.width / width)
        if scale < 0.75:
            raise ValueError("Display equation is too wide to remain readable; split its source expression")
        image = Image(str(path), width=width * scale, height=height * scale)
        image.hAlign = "CENTER"
        image.spaceBefore, image.spaceAfter = 7, 9
        return image

    def resource_path(self, uri):
        if urlparse(uri).scheme in ("http", "https"):
            raise ValueError(f"Remote image is not fetched automatically: {uri}")
        p = Path(uri)
        candidates = [p] if p.is_absolute() else [self.resource_root / p, self.input_dir / p]
        for candidate in candidates:
            if candidate.is_file(): return candidate.resolve()
        raise FileNotFoundError(f"Image not found under resource root or input directory: {uri}")

    def figure(self, image_node, caption_nodes=None):
        c = image_node["c"]
        path = self.resource_path(c[2][0])
        caption_nodes = caption_nodes or c[1]
        with PILImage.open(path) as im:
            pixw, pixh = im.size
        width = self.width
        height = width * pixh / pixw
        maxheight = 430
        if height > maxheight:
            width *= maxheight / height
            height = maxheight
        img = Image(str(path), width=width, height=height)
        img.hAlign = "CENTER"
        number = len(self.figures) + 1
        caption = Paragraph(f"<b>Figure {number}.</b> " + self.inline(caption_nodes, 8.6), self.styles["caption"])
        self.figures.append({"number": number, "source": str(path),
                             "sha256": sha256_file(path), "caption": inline_plain(caption_nodes),
                             "pixel_width": pixw, "pixel_height": pixh,
                             "display_width_pt": width, "display_height_pt": height,
                             "effective_dpi": pixw / (width / 72)})
        return KeepTogether([Spacer(1, 6), img, caption])

    @staticmethod
    def find_images(nodes):
        found = []
        for n in nodes:
            if isinstance(n, dict):
                if n.get("t") == "Image": found.append(n)
                elif isinstance(n.get("c"), list): found.extend(MarkdownReview.find_images(n["c"]))
            elif isinstance(n, list): found.extend(MarkdownReview.find_images(n))
        return found

    def table(self, c):
        _, caption, colspecs, head, bodies, foot = c
        header_rows = head[1]
        rows = list(header_rows)
        for body in bodies: rows.extend(body[2]); rows.extend(body[3])
        rows.extend(foot[1])
        ncols = len(colspecs)
        if ncols == 0 or not rows: raise ValueError("Empty table")
        # Pipe tables have unit cell spans. Preserve other spans rather than
        # flattening away their meaning; malformed rows fail explicitly.
        grid, spans = [], []
        occupied = {}
        for ri, row in enumerate(rows):
            out = [None] * ncols
            ci = 0
            for cell in row[1]:
                while ci < ncols and occupied.get((ri, ci)): ci += 1
                if ci >= ncols: raise ValueError("Table has excess cells")
                _, align, rowspan, colspan, blocks = cell
                out[ci] = blocks
                for rr in range(ri, ri + rowspan):
                    for cc in range(ci, ci + colspan):
                        if rr != ri or cc != ci: occupied[(rr, cc)] = True
                if rowspan > 1 or colspan > 1:
                    spans.append(("SPAN", (ci, ri), (ci + colspan - 1, ri + rowspan - 1)))
                ci += colspan
            grid.append(out)
        plains = [[block_plain(cell or []) for cell in row] for row in grid]
        bodyrows = plains[len(header_rows):]
        numeric = []
        for col in range(ncols):
            values = [row[col] for row in bodyrows if row[col]]
            numeric.append(bool(values) and sum(bool(re.fullmatch(r"[\d.,/%+−-]+|N/A|Yes|No|null|—", v)) for v in values) >= len(values)*0.7)
        # Allocate text-bearing columns more space than numeric columns. Column
        # headings remain wrapped Paragraphs and every page repeats the header.
        if ncols == 5 and not numeric[0] and not numeric[1]:
            weights = [0.24, 0.20, 0.16, 0.19, 0.21]
        elif ncols == 5 and not numeric[0] and all(numeric[1:]):
            weights = [0.39, 0.1525, 0.1525, 0.1525, 0.1525]
        elif ncols == 3 and not numeric[0]:
            weights = [0.48, 0.26, 0.26]
        else:
            weights = []
            for col in range(ncols):
                chars = max((len(row[col]) for row in plains), default=8)
                weights.append(1.0 if numeric[col] else min(3.0, 0.8 + chars / 20))
            total = sum(weights); weights = [x / total for x in weights]
        widths = [self.width * weight for weight in weights]
        size = 8.6 if ncols <= 5 else 8.0
        data = []
        for ri, row in enumerate(grid):
            output = []
            for ci, blocks in enumerate(row):
                heading = ri < len(header_rows)
                alignment = TA_RIGHT if colspecs[ci][0]["t"] == "AlignRight" else TA_LEFT
                if colspecs[ci][0]["t"] == "AlignCenter": alignment = TA_CENTER
                style = ParagraphStyle(f"cell_{ri}_{ci}", parent=self.styles["body"],
                                       fontName="ReviewSans-Bold" if heading else "ReviewSerif",
                                       fontSize=size - 0.2 if heading else size,
                                       leading=11.0, spaceAfter=0,
                                       rightIndent=0,
                                       textColor=colors.white if heading else INK,
                                       alignment=alignment, allowWidows=1, allowOrphans=1)
                cellparas = []
                for block in blocks or []:
                    if block["t"] in ("Para", "Plain"): cellparas.append(self.paragraph(block["c"], style))
                    else: raise ValueError(f"Unsupported block in table cell: {block['t']}")
                output.append(cellparas or "")
            data.append(output)
        table = LongTable(data, colWidths=widths, repeatRows=len(header_rows),
                          splitByRow=1, splitInRow=0, hAlign="LEFT", spaceBefore=5, spaceAfter=10)
        commands = [("VALIGN", (0,0),(-1,-1),"TOP"),
                    ("LEFTPADDING", (0,0),(-1,-1),6),
                    ("RIGHTPADDING", (0,0),(-1,-1),6),
                    ("TOPPADDING", (0,0),(-1,-1),5),
                    ("BOTTOMPADDING", (0,0),(-1,-1),5),
                    ("LINEBELOW", (0,-1),(-1,-1),0.5,RULE)]
        if header_rows:
            commands.append(("BACKGROUND", (0,0),(-1,len(header_rows)-1),NAVY))
        for ri in range(len(header_rows), len(rows)):
            if (ri-len(header_rows)) % 2 == 1:
                commands.append(("BACKGROUND", (0,ri),(-1,ri),PALE))
        if len(rows) >= len(header_rows) + 2:
            commands.extend([
                ("NOSPLIT", (0,len(header_rows)),(-1,len(header_rows)+1)),
                ("NOSPLIT", (0,len(rows)-2),(-1,len(rows)-1)),
            ])
        # Keep a labeled condition together with its blank-label continuation
        # rows where practical, so a broken page cannot lose condition identity.
        starts = [i for i in range(len(header_rows),len(rows)) if plains[i][0]]
        for i, start in enumerate(starts):
            end = (starts[i+1] if i+1 < len(starts) else len(rows)) - 1
            if end > start:
                commands.append(("NOSPLIT", (0,start),(-1,end)))
            if start > len(header_rows):
                commands.append(("LINEABOVE", (0,start),(-1,start),0.25,RULE))
        commands.extend(spans)
        table.setStyle(TableStyle(commands))
        self.tables.append({"rows":len(rows), "header_rows":len(header_rows), "columns":ncols,
                            "widths_pt":widths, "body_font_size_pt":size,
                            "headers": plains[:len(header_rows)]})
        capblocks = caption[1]
        if capblocks:
            cap = Paragraph(block_plain(capblocks), self.styles["caption"])
            return [cap, table]
        return [table]

    def blocks(self, blocks, indent=0):
        result = []
        for index, b in enumerate(blocks):
            tag, c = b.get("t"), b.get("c")
            if tag == "Header":
                level, attr, nodes = c
                label = inline_plain(nodes)
                if label.lower().strip() == "references": self.in_references = True
                if level > 1: self.front_matter = False
                style = self.styles["title" if level == 1 else "h2" if level == 2 else "h3" if level == 3 else "h4"]
                if level > 1: result.append(CondPageBreak(68))
                p = self.paragraph(nodes, style)
                if level > 1:
                    p.outline_level = max(0, min(level-2, 2))
                    p.outline_key = attr[0] or f"heading_{self.heading_count}"
                    self.heading_count += 1
                result.append(p)
            elif tag in ("Para", "Plain"):
                if len(c) == 1 and c[0]["t"] == "Math" and c[0]["c"][0]["t"] == "DisplayMath":
                    result.append(self.display_math(c[0]["c"][1]))
                elif len(c) == 1 and c[0]["t"] == "Image":
                    result.append(self.figure(c[0]))
                else:
                    if self.front_matter and any(n["t"] == "SoftBreak" for n in c):
                        c = [{"t":"LineBreak"} if n["t"] == "SoftBreak" else n for n in c]
                        p = self.paragraph(c,self.styles["front"])
                    else:
                        p = self.paragraph(c)
                    if index + 1 < len(blocks):
                        following = blocks[index+1]
                        contents = following.get("c",[])
                        display_next = (following["t"] in ("Para","Plain") and
                                        len(contents) == 1 and contents[0]["t"] == "Math" and
                                        contents[0]["c"][0]["t"] == "DisplayMath")
                        if display_next or following["t"] == "Table":
                            p.keepWithNext = True
                    result.append(p)
            elif tag == "Figure":
                _, caption, content = c
                images = self.find_images(content)
                if len(images) != 1: raise ValueError("A Figure must contain exactly one image")
                captions = []
                for cb in caption[1]:
                    if cb["t"] in ("Para", "Plain"):
                        if captions: captions.append({"t":"Space"})
                        captions.extend(cb["c"])
                result.append(self.figure(images[0], captions))
            elif tag == "Table": result.extend(self.table(c))
            elif tag in ("BulletList", "OrderedList"):
                items = c if tag == "BulletList" else c[1]
                start = 1 if tag == "BulletList" else c[0][0]
                for i, item in enumerate(items):
                    marker = "•" if tag == "BulletList" else f"{start+i}."
                    for j, ib in enumerate(item):
                        if ib["t"] in ("Plain", "Para"):
                            style = ParagraphStyle("list", parent=self.styles["body"],
                                                   leftIndent=14+indent, firstLineIndent=0,
                                                   bulletIndent=indent, spaceAfter=4,
                                                   alignment=TA_LEFT)
                            result.append(Paragraph(self.inline(ib["c"],style.fontSize),style,
                                                    bulletText=marker if j == 0 else None))
                        else: result.extend(self.blocks([ib],indent+14))
                result.append(Spacer(1,3))
            elif tag == "BlockQuote":
                for item in c:
                    if item["t"] in ("Para", "Plain"):
                        result.append(self.paragraph(item["c"],self.styles["quote"]))
                    else: result.extend(self.blocks([item]))
            elif tag == "CodeBlock":
                result.append(XPreformatted(esc(c[1]),self.styles["code"],maxLineLength=95))
            elif tag == "HorizontalRule":
                result.append(HRFlowable(width="100%",thickness=.5,color=RULE,spaceBefore=8,spaceAfter=8))
            elif tag == "Div": result.extend(self.blocks(c[1]))
            elif tag == "Null": continue
            elif tag == "RawBlock" and c[0] in ("tex", "latex") and c[1].strip() in (r"\newpage",r"\pagebreak"):
                result.append(PageBreak())
            elif tag == "RawBlock" and c[0] == "html" and c[1].strip().startswith("<!--"):
                continue
            else:
                raise ValueError(f"Unsupported block node {tag}; refusing silent content loss")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--resource-root",required=True,type=Path)
    parser.add_argument("--link-base-url",default=None,
                        help="Canonical repository URL ending in the resource-root directory")
    parser.add_argument("--body-size",type=float,default=10.1)
    parser.add_argument("--page-size",choices=("letter","a4"),default="letter")
    parser.add_argument("--running-title",default="HUMANOID NAVIGATION UNDER ACTUATOR UNCERTAINTY")
    parser.add_argument("--review-label",default="Research review draft | Simulation evidence")
    parser.add_argument("--author",default="Prasuna Chatla")
    args = parser.parse_args()
    if not 9.5 <= args.body_size <= 10.5: parser.error("--body-size must be between 9.5 and 10.5 pt")
    if not args.input.is_file(): parser.error("Input Markdown does not exist")
    if not args.resource_root.is_dir(): parser.error("Resource root does not exist")
    if not shutil.which("pandoc"): parser.error("Pandoc is required as the local Markdown AST parser")
    args.output.parent.mkdir(parents=True,exist_ok=True)
    # Pandoc JSON records the manuscript as read once; concurrent edits by another
    # author cannot change the AST halfway through this build.
    source_bytes = args.input.read_bytes()
    completed = subprocess.run(["pandoc","--from","markdown+tex_math_dollars","--to","json"],
                               input=source_bytes,check=True,capture_output=True)
    ast = json.loads(completed.stdout)
    font_paths = register_fonts()
    pagesize = letter if args.page_size == "letter" else A4
    width = pagesize[0] - 96
    renderer = MarkdownReview(args,width)
    title = next((inline_plain(b["c"][2]) for b in ast["blocks"] if b["t"] == "Header" and b["c"][0] == 1), args.input.stem)
    doc = ReviewDoc(str(args.output),pagesize=pagesize,
                    leftMargin=48,rightMargin=48,topMargin=53,bottomMargin=49,
                    title=title,author=args.author,subject="Research review; simulation development evidence",
                    running_title=normalized_text(args.running_title),
                    review_label=normalized_text(args.review_label),
                    pageCompression=1,allowSplitting=1)
    story = renderer.blocks(ast["blocks"])
    if renderer.notes:
        story.append(Paragraph("Notes",renderer.styles["h2"]))
        for index, note in enumerate(renderer.notes,1):
            for b in note:
                if b["t"] not in ("Plain","Para"): raise ValueError("Complex footnote is not supported")
                story.append(Paragraph(f"{index}. " + renderer.inline(b["c"],9),renderer.styles["reference"]))
    doc.build(story)
    manifest = {
        "schema_version":1, "status":"layout_render_only; scientific claims come from input",
        "input":str(args.input.resolve()),"input_sha256":hashlib.sha256(source_bytes).hexdigest(),
        "output":str(args.output.resolve()),"output_sha256":sha256_file(args.output),
        "resource_root":str(args.resource_root.resolve()),"link_base_url":args.link_base_url,
        "pandoc_api_version":ast["pandoc-api-version"],
        "renderer_versions":{"python":sys.version.split()[0],
                             "reportlab":reportlab.Version,
                             "matplotlib":matplotlib.__version__,
                             "numpy":np.__version__},
        "page_count":doc.page_count,"page_size_pt":list(pagesize),
        "body_font_size_pt":args.body_size,"body_leading_pt":renderer.styles["body"].leading,
        "fonts":font_paths,"math_count":len(renderer.math.records),
        "display_math_count":sum(x["display"] for x in renderer.math.records),
        "math":renderer.math.records,"tables":renderer.tables,"figures":renderer.figures,
        "links":renderer.links,"outline":doc.outline,
        "warnings":[] if args.link_base_url else ["Relative links retain their original path; supply --link-base-url for a portable repository PDF"],
    }
    record = args.output.with_suffix(".render.json")
    record.write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps({"pdf":str(args.output.resolve()),"pages":doc.page_count,
                      "math":manifest["math_count"],"tables":len(renderer.tables),
                      "figures":len(renderer.figures),"manifest":str(record.resolve())},indent=2))


if __name__ == "__main__":
    main()
