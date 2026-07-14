"""Render a markdown distillate to PDF for bundling into a Custom GPT's
Knowledge files. Minimal markdown-subset renderer (headings, bullets, pipe
tables, paragraphs) via reportlab — same approach as the prior
RNAiCropDesignerGPT project's knowledge/render_pdf.py, generalized to take
any input/output path instead of one hardcoded manual.

Usage:
    python knowledge/render_pdf.py <input.md> [output.pdf]

Typical call site: ArbitrageVault/gpts/<slug>/distillate.md ->
ArbitrageVault/gpts/<slug>/distillate.pdf, per section 0.5's "what the user
gets back" table.
"""
from __future__ import annotations

import sys
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

styles = getSampleStyleSheet()
h1 = ParagraphStyle("H1", parent=styles["Heading1"], spaceBefore=14, spaceAfter=8)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], spaceBefore=12, spaceAfter=6)
h3 = ParagraphStyle("H3", parent=styles["Heading3"], spaceBefore=10, spaceAfter=4)
body = ParagraphStyle("Body", parent=styles["BodyText"], spaceAfter=6, leading=14)
mono_cell = ParagraphStyle("Mono", parent=styles["BodyText"], fontSize=7.5, leading=9)


def _inline(text: str) -> str:
    while "**" in text:
        text = text.replace("**", "<b>", 1).replace("**", "</b>", 1)
    while "`" in text:
        text = text.replace("`", "<font face='Courier'>", 1).replace("`", "</font>", 1)
    return text


def _parse_table(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    return rows


def build_story(src: Path) -> list:
    story: list = []
    lines = src.read_text(encoding="utf-8").splitlines()
    i = 0
    bullets: list[str] = []
    para_buf: list[str] = []

    def flush_bullets() -> None:
        if bullets:
            story.append(
                ListFlowable([ListItem(Paragraph(_inline(b), body)) for b in bullets], bulletType="bullet")
            )
            bullets.clear()

    def flush_para() -> None:
        if para_buf:
            story.append(Paragraph(_inline(" ".join(para_buf)), body))
            para_buf.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            flush_bullets()
            flush_para()
            i += 1
            continue
        if stripped.startswith("```"):
            flush_bullets()
            flush_para()
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            story.append(Paragraph("<font face='Courier' size=7>" + "<br/>".join(block) + "</font>", body))
            i += 1
            continue
        if stripped.startswith("# "):
            flush_bullets()
            flush_para()
            story.append(Paragraph(_inline(stripped[2:]), h1))
        elif stripped.startswith("## "):
            flush_bullets()
            flush_para()
            story.append(Paragraph(_inline(stripped[3:]), h2))
        elif stripped.startswith("### "):
            flush_bullets()
            flush_para()
            story.append(Paragraph(_inline(stripped[4:]), h3))
        elif stripped.startswith("- "):
            flush_para()
            bullets.append(stripped[2:])
        elif stripped.startswith("|"):
            flush_bullets()
            flush_para()
            table_lines = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            rows = _parse_table(table_lines)
            wrapped = [[Paragraph(_inline(c), mono_cell) for c in row] for row in rows]
            ncols = max(len(r) for r in wrapped)
            col_width = (LETTER[0] - 1.6 * inch) / ncols
            table = Table(wrapped, colWidths=[col_width] * ncols, repeatRows=1)
            table.setStyle(
                TableStyle(
                    [
                        ("GRID", (0, 0), (-1, -1), 0.5, "#999999"),
                        ("BACKGROUND", (0, 0), (-1, 0), "#e5e7eb"),
                        ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ]
                )
            )
            story.append(table)
            story.append(Spacer(1, 8))
            continue
        else:
            flush_bullets()
            para_buf.append(stripped)
        i += 1
    flush_bullets()
    flush_para()
    return story


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit("usage: python knowledge/render_pdf.py <input.md> [output.pdf]")
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".pdf")
    doc = SimpleDocTemplate(
        str(out),
        pagesize=LETTER,
        topMargin=0.7 * inch,
        bottomMargin=0.7 * inch,
        leftMargin=0.8 * inch,
        rightMargin=0.8 * inch,
        title=src.stem,
    )
    doc.build(build_story(src))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
