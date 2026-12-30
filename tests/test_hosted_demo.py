import unittest

from services.citations import ABSTENTION
from services.hosted_demo import (
    HostedDemoStore, HostedEvidenceEngine, sample_uploads, validate_hosted_uploads,
)
from services.pdf_processor import extract_pdf_pages
from services.text_splitter import create_document_chunks, TextChunk


class HostedDemoTests(unittest.TestCase):
    def setUp(self):
        self.uploads = sample_uploads()
        self.files = tuple((f.name, f.getvalue()) for f in self.uploads)
        self.chunks = [
            c for f in self.uploads
            for c in create_document_chunks(extract_pdf_pages(f, f.name))
        ]
        self.store = HostedDemoStore()
        self.store.build(self.chunks)
        self.engine = HostedEvidenceEngine()

    def answer(self, question):
        results = self.engine.rerank_results(question, self.store.search(question))
        return "".join(self.engine.stream_answer(question, results))

    def test_real_sample_pdfs(self):
        self.assertEqual(len(self.uploads), 6)
        self.assertEqual(len(self.chunks), 12)
        self.assertTrue(all(data.startswith(b"%PDF") for _, data in self.files))
        validate_hosted_uploads(self.files)

    def test_password_citation(self):
        answer = self.answer("What is the minimum password length?")
        self.assertIn("14 characters", answer)
        self.assertIn("[Security.pdf, Page 1]", answer)
        self.assertTrue(self.engine.last_audit.valid)

    def test_multi_page_evidence(self):
        answer = self.answer("Who authorizes international trips and how much is allowed per domestic hotel night?")
        self.assertIn("director approval", answer)
        self.assertIn("$160", answer)
        self.assertIn("[Travel.pdf, Page 1]", answer)
        self.assertIn("[Travel.pdf, Page 2]", answer)
        self.assertTrue(self.engine.last_audit.valid)

    def test_unsupported_abstention(self):
        self.assertEqual(self.answer("What is the office parking fee?"), ABSTENTION)
        self.assertTrue(self.engine.last_audit.abstained)

    def test_real_new_document(self):
        self.store.build([TextChunk("one", "Example.pdf", 3, "The satellite calibration interval is 45 days.")])
        answer = self.answer("What is the satellite calibration interval?")
        self.assertIn("45 days", answer)
        self.assertIn("[Example.pdf, Page 3]", answer)

    def test_cache_is_corpus_local(self):
        self.answer("What is the minimum password length?")
        self.assertFalse(self.store.last_cache_hit)
        self.answer("What is the minimum password length?")
        self.assertTrue(self.store.last_cache_hit)
        self.store.build([])
        self.assertEqual(self.answer("What is the minimum password length?"), ABSTENTION)
        self.assertFalse(self.store.last_cache_hit)

    def test_upload_limits(self):
        with self.assertRaises(ValueError):
            validate_hosted_uploads(self.files + self.files[:1])
        with self.assertRaises(ValueError):
            validate_hosted_uploads((("big.pdf", b"x" * (10 * 1024 * 1024 + 1)),))


if __name__ == "__main__":
    unittest.main()
