import json
import tempfile
import unittest
from pathlib import Path

from evaluation.pdf_fixture import build_pdf_corpus


class PDFPipelineTests(unittest.TestCase):
    def test_synthetic_corpus_round_trip(self):
        dataset = json.loads((Path(__file__).parents[1] / "evaluation/dataset.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            chunks = build_pdf_corpus(dataset["chunks"], Path(temp))
            self.assertEqual(len(chunks), 12)
            self.assertEqual(len(list(Path(temp).glob("*.pdf"))), 6)
            self.assertEqual({chunk.chunk_id: chunk.text for chunk in chunks},
                             {row["chunk_id"]: row["text"] for row in dataset["chunks"]})

    def test_reject_duplicate_page_annotations(self):
        row = {"chunk_id": "a", "document_name": "a.pdf", "page_number": 1, "text": "text"}
        with self.assertRaises(ValueError):
            build_pdf_corpus([row, row])

    def test_reject_path_escape(self):
        row = {"chunk_id": "a", "document_name": "../a.pdf", "page_number": 1, "text": "text"}
        with self.assertRaises(ValueError):
            build_pdf_corpus([row])
