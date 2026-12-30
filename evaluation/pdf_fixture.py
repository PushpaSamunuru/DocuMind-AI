"""Create harmless synthetic PDFs and ingest them through DocuMind's real parser."""
from collections import defaultdict
from pathlib import Path

import fitz

from services.pdf_processor import extract_pdf_pages
from services.text_splitter import create_document_chunks


def build_pdf_corpus(rows, output_dir: Path | None = None):
    """Reconstruct one page per annotated chunk and verify extracted gold evidence.

    The fixture intentionally has one short chunk per page; preserve its gold
    ID after verifying the application's actual PDF extraction/chunking output.
    """
    by_document = defaultdict(list)
    for row in rows:
        by_document[row["document_name"]].append(row)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for filename, pages in sorted(by_document.items()):
        if Path(filename).name != filename or not filename.endswith(".pdf"):
            raise ValueError("Fixture filenames must be simple PDF names")
        pages = sorted(pages, key=lambda row: row["page_number"])
        gold = {row["page_number"]: row for row in pages}
        if len(gold) != len(pages) or list(gold) != list(range(1, len(pages)+1)):
            raise ValueError("Fixture requires unique, consecutive pages")
        with fitz.open() as pdf:
            for row in pages:
                page = pdf.new_page()
                remainder = page.insert_textbox(
                    fitz.Rect(60, 72, page.rect.width-60, page.rect.height-72),
                    row["text"], fontsize=12, fontname="helv", lineheight=1.4,
                )
                if remainder < 0:
                    raise ValueError("Fixture text does not fit a page")
            data = pdf.tobytes()
        if output_dir is not None:
            (output_dir / filename).write_bytes(data)
        extracted = extract_pdf_pages(data, filename)
        chunks = create_document_chunks(extracted)
        if len(chunks) != len(pages):
            raise RuntimeError("Fixture PDF did not produce the expected page chunks")
        for chunk in chunks:
            expected = gold[chunk.page_number]
            if chunk.text != " ".join(expected["text"].split()):
                raise RuntimeError(f"PDF extraction differs from gold text: {filename}")
            chunk.chunk_id = expected["chunk_id"]
            results.append(chunk)
    return results
