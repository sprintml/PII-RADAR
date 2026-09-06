"""Optional artifact QA using PyMuPDF; never needed to render the figures."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from .data import DataError, read_json, sha256, write_json


def check_outputs(config: dict, components: list[str], *, contact_sheets=False) -> dict:
    try:
        import pymupdf
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise DataError("Output QA needs PyMuPDF; install the plots-qa extra") from exc

    report = {"components": {}, "errors": []}

    def fail(message):
        report["errors"].append(message)

    for component in components:
        root = config["output_root"] / component
        manifest = read_json(root / "manifest.json")
        figures = [a for a in manifest["artifacts"] if a["kind"] == "figure"]
        tables = [a for a in manifest["artifacts"] if a["kind"] == "table"]
        for name, digest in {
            **manifest["output_hashes"],
            **manifest.get("supplementary_hashes", {}),
        }.items():
            path = root / name
            if not path.is_file() or sha256(path) != digest:
                fail(f"Missing or changed output: {path}")
        for name, digest in manifest["code_sha256"].items():
            if sha256(Path(__file__).parent / name) != digest:
                fail(f"Code changed since rendering: {name}; re-render")
        if sha256(config["data_root"] / "bundle.json") != manifest["bundle_sha256"]:
            fail(f"{component}: input bundle changed since rendering")
        previews = []
        spans_checked = 0
        for item in figures:
            stem = root / item["section"] / item["name"]
            if "png" in item["formats"]:
                with Image.open(stem.with_suffix(".png")) as image:
                    expected = [
                        int(item[f"{dim}_inches"] * manifest["render_settings"]["dpi"])
                        for dim in ("width", "height")
                    ]
                    if any(abs(a - e) > 1 for a, e in zip(image.size, expected)):
                        fail(f"Wrong PNG pixel dimensions: {stem}")
                    if image.getbbox() is None:
                        fail(f"Empty PNG: {stem}")
                    if contact_sheets:
                        thumbnail = image.convert("RGB")
                        thumbnail.thumbnail((640, 430))
                        previews.append((item["name"], thumbnail))
            if "svg" in item["formats"]:
                tree = ET.parse(stem.with_suffix(".svg"))
                if not any(node.tag.endswith("text") for node in tree.iter()):
                    fail(f"SVG has no editable text: {stem}")
            if "pdf" in item["formats"]:
                with pymupdf.open(stem.with_suffix(".pdf")) as document:
                    if len(document) != 1:
                        fail(f"Figure PDF must have one page: {stem}")
                    page = document[0]
                    for actual, key in [
                        (page.rect.width, "width_inches"),
                        (page.rect.height, "height_inches"),
                    ]:
                        if abs(actual - item[key] * 72) > 0.05:
                            fail(f"PDF lost native paper dimensions: {stem}")
                    for font in page.get_fonts():
                        if font[2] == "Type3":
                            fail(f"Type-3 font in publication PDF: {stem}")
                    for block in page.get_text("dict")["blocks"]:
                        for line in block.get("lines", []):
                            for span in line["spans"]:
                                spans_checked += 1
                                x0, y0, x1, y1 = span["bbox"]
                                if (
                                    min(x0, y0) < -0.5
                                    or x1 > page.rect.width + 0.5
                                    or y1 > page.rect.height + 0.5
                                ):
                                    fail(
                                        f"Text extends outside PDF: {stem}: {span['text']!r}"
                                    )
                    if not page.get_text().strip():
                        fail(f"Figure lacks extractable text: {stem}")
        with pymupdf.open(root / "figures.pdf") as document:
            if len(document) != len(figures):
                fail(f"Figure review book is incomplete: {root}")
        table_pdf = root / "tables.pdf"
        table_log = root / "tables.log"
        pages = 0
        if not table_pdf.is_file() or not table_log.is_file():
            fail(f"Compile the table book before QA: {root / 'tables.tex'}")
        else:
            with pymupdf.open(table_pdf) as document:
                pages = len(document)
                text = "\n".join(page.get_text() for page in document)
                numbers = set(map(int, re.findall(r"Table\s+(\d+)\s*:", text)))
                if numbers != set(range(1, len(tables) + 1)):
                    fail(
                        f"Compiled table book lacks captions/tables: {root}, found {numbers}"
                    )
                for page in document:
                    for word in page.get_text("words"):
                        if (
                            word[0] < -0.5
                            or word[1] < -0.5
                            or word[2] > page.rect.width + 0.5
                            or word[3] > page.rect.height + 0.5
                        ):
                            fail(
                                f"Table text extends outside page {page.number + 1}: {root}"
                            )
            log = table_log.read_text()
            for match in re.finditer(
                r"(?:Overfull|Missing character|^!).*", log, re.MULTILINE
            ):
                fail(f"LaTeX layout/error diagnostic in {root}: {match[0]}")
            if table_pdf.stat().st_mtime < (root / "tables.tex").stat().st_mtime:
                fail(f"Compiled table PDF is older than its source: {root}")
        if contact_sheets:
            for start in range(0, len(previews), 6):
                sheet = Image.new("RGB", (1320, 1425), "white")
                draw = ImageDraw.Draw(sheet)
                for offset, (name, thumbnail) in enumerate(previews[start : start + 6]):
                    x, y = (offset % 2) * 660, (offset // 2) * 475
                    draw.text((x + 10, y + 4), name, fill="black")
                    sheet.paste(thumbnail, (x + (660 - thumbnail.width) // 2, y + 30))
                sheet.save(root / f"contact_sheet_{start // 6 + 1}.png")
        report["components"][component] = {
            "figures": len(figures),
            "latex_tables": len(tables),
            "table_book_pages": pages,
            "pdf_text_spans_checked": spans_checked,
        }
    report["passed"] = not report["errors"]
    report["scope"] = (
        "Output hashes, source/code bindings, native dimensions, editable SVG text, embedded PDF fonts, text within page bounds, complete figure/table books, and TeX overflow/missing glyph diagnostics. Contact sheets support separate human visual review; these checks do not establish aesthetics or scientific claims."
    )
    write_json(config["output_root"] / "quality_report.json", report)
    return report
