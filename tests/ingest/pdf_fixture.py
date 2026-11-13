"""Build a tiny text PDF for parser tests, so no test depends on the large demo PDFs."""

from pathlib import Path

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject


def _page_stream(lines: list[str]) -> bytes:
    """One text line per 14 points down the page; "" leaves a gap, which pypdf's layout
    extraction reads back as a blank line (a paragraph break)."""
    ops = ["BT /F1 11 Tf 14 TL 72 740 Td"]
    for line in lines:
        escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        ops.append(f"({escaped}) Tj T*")
    ops.append("ET")
    return "\n".join(ops).encode("latin-1")


def make_pdf(
    path: Path,
    pages: list[list[str]],
    outline: list[tuple[str, int]] = (),
    labels: list[tuple[int, str]] = (),
) -> Path:
    """Write a PDF with one page per list of lines. `outline` is (title, 0-based page index);
    `labels` is (0-based first page index, style) such as (0, "/r") for roman numerals."""
    writer = PdfWriter()
    font = writer._add_object(
        DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
    )
    for lines in pages:
        page = writer.add_blank_page(width=612, height=792)
        stream = DecodedStreamObject()
        stream.set_data(_page_stream(lines))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
        )
    for title, index in outline:
        writer.add_outline_item(title, index)
    for index, style in labels:
        writer.set_page_label(index, len(pages) - 1, style=style)
    with open(path, "wb") as handle:
        writer.write(handle)
    return path
