"""Generate the submission proposal and the detailed overview as Word documents."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parent


def _set_run_font(run, name: str = "Times New Roman", size: int = 12, bold: bool = False):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def _add_inline_runs(
    paragraph,
    text: str,
    font_name: str = "Times New Roman",
    size: int = 12,
    bold_all: bool = False,
):
    parts = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = paragraph.add_run(part[2:-2])
            _set_run_font(run, font_name, size, bold=True)
        elif part.startswith("`") and part.endswith("`"):
            run = paragraph.add_run(part[1:-1])
            _set_run_font(run, "Consolas", max(size - 2, 8), bold=bold_all)
        else:
            run = paragraph.add_run(part)
            _set_run_font(run, font_name, size, bold=bold_all)


def _set_single_spacing(paragraph):
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)


def _setup_a4(doc: Document, margin_cm: float = 2.0):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(margin_cm)
    section.bottom_margin = Cm(margin_cm)
    section.left_margin = Cm(margin_cm)
    section.right_margin = Cm(margin_cm)


def build_proposal(md_path: Path, out_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    doc.core_properties.title = "COMP3057 Project Proposal"
    doc.core_properties.subject = "COMP3057 Individual Capstone Project"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    _setup_a4(doc, margin_cm=1.5)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.space_after = Pt(0)

    header_paragraph = doc.sections[0].header.paragraphs[0]
    header_paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header_run = header_paragraph.add_run("COMP3057 Project Proposal")
    _set_run_font(header_run, "Times New Roman", 12)

    for raw in lines:
        line = raw.rstrip()
        if not line:
            continue
        if line.startswith("# "):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_after = Pt(6)
            _add_inline_runs(paragraph, line[2:].strip(), size=12, bold_all=True)
        elif line.startswith("## "):
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.space_before = Pt(4)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.keep_with_next = True
            _add_inline_runs(paragraph, line[3:].strip(), size=12, bold_all=True)
        else:
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_inline_runs(paragraph, line, size=12)

    doc.save(out_path)
    return out_path


def build_overview(md_path: Path, out_path: Path):
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()
    doc.core_properties.title = "COMP3057 Project Overview"
    doc.core_properties.subject = "COMP3057 Individual Capstone Project"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""
    _setup_a4(doc, margin_cm=2.0)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    style.paragraph_format.line_spacing = 1.15
    style.paragraph_format.space_after = Pt(4)

    index = 0
    while index < len(lines):
        line = lines[index].rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            index += 1
            code_lines = []
            while index < len(lines) and not lines[index].strip().startswith("```"):
                code_lines.append(lines[index])
                index += 1
            index += 1
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.4)
            paragraph.paragraph_format.space_after = Pt(4)
            for code_index, code_line in enumerate(code_lines):
                if code_index:
                    paragraph.add_run().add_break()
                run = paragraph.add_run(code_line)
                _set_run_font(run, "Consolas", 9)
            continue

        if stripped.startswith("|"):
            table_lines = []
            while index < len(lines) and lines[index].strip().startswith("|"):
                table_lines.append(lines[index].strip())
                index += 1
            rows = []
            for table_line in table_lines:
                cells = [cell.strip() for cell in table_line.strip("|").split("|")]
                if all(set(cell) <= set("-: ") for cell in cells):
                    continue
                rows.append(cells)
            if rows:
                width = max(len(row) for row in rows)
                table = doc.add_table(rows=len(rows), cols=width)
                table.style = "Table Grid"
                for row_index, row in enumerate(rows):
                    for column_index in range(width):
                        cell = table.cell(row_index, column_index)
                        cell.text = ""
                        paragraph = cell.paragraphs[0]
                        text = row[column_index] if column_index < len(row) else ""
                        _add_inline_runs(
                            paragraph,
                            text,
                            size=9,
                            bold_all=(row_index == 0),
                        )
                        paragraph.paragraph_format.space_after = Pt(0)
                doc.add_paragraph()
            continue

        if stripped.startswith("# "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(10)
            paragraph.paragraph_format.space_after = Pt(4)
            _add_inline_runs(paragraph, stripped[2:].strip(), size=16, bold_all=True)
        elif stripped.startswith("## "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(8)
            paragraph.paragraph_format.space_after = Pt(3)
            _add_inline_runs(paragraph, stripped[3:].strip(), size=13, bold_all=True)
        elif stripped.startswith("### "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(2)
            _add_inline_runs(paragraph, stripped[4:].strip(), size=12, bold_all=True)
        elif stripped.startswith("- ") or stripped.startswith("* "):
            paragraph = doc.add_paragraph(style="List Bullet")
            _add_inline_runs(paragraph, stripped[2:].strip(), size=11)
        elif re.match(r"^\d+\.\s", stripped):
            paragraph = doc.add_paragraph(style="List Number")
            _add_inline_runs(paragraph, re.sub(r"^\d+\.\s", "", stripped), size=11)
        elif stripped.startswith("> "):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.5)
            _add_inline_runs(paragraph, stripped[2:].strip(), size=11)
            for run in paragraph.runs:
                run.italic = True
        elif stripped == "---":
            pass
        else:
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _add_inline_runs(paragraph, stripped, size=11)

        index += 1

    doc.save(out_path)
    return out_path


def build_all():
    proposal = build_proposal(
        ROOT / "PROPOSAL_FINAL.md", ROOT / "COMP3057_Project_Proposal_Final.docx"
    )
    overview = build_overview(
        ROOT / "PROJECT_OVERVIEW.md", ROOT / "PROJECT_OVERVIEW.docx"
    )
    print(f"Wrote {proposal}")
    print(f"Wrote {overview}")


if __name__ == "__main__":
    build_all()
