import unittest
import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

from src import validate_data


class TestValidateData(unittest.TestCase):

    def setUp(self):
        """Create isolated temporary folders for each test."""

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.root = Path(self.temp_dir.name)
        self.extracted_dir = self.root / "extracted_text"
        self.chunks_dir = self.root / "chunks"

        self.extracted_dir.mkdir()
        self.chunks_dir.mkdir()

        self.paths_patch = patch.multiple(
            validate_data,
            PROJECT_ROOT=self.root,
            EXTRACTED_DIR=self.extracted_dir,
            CHUNKS_DIR=self.chunks_dir,
        )
        self.paths_patch.start()
        self.addCleanup(self.paths_patch.stop)

    def write_json(self, path, data):
        """Write test data as JSON."""
        path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def valid_page(self):
        return {
            "source_file": "sample.pdf",
            "source_path": "data/raw/sample.pdf",
            "pdf_page": 1,
            "text": "Sample technical content.",
        }

    def valid_chunk(self):
        return {
            "chunk_id": "sample_page_1_chunk_1",
            "source_file": "sample.pdf",
            "source_path": "data/raw/sample.pdf",
            "pdf_page": 1,
            "chunk_number": 1,
            "text": "Sample technical content.",
        }

    def test_valid_extracted_page_passes(self):
        self.write_json(
            self.extracted_dir / "sample.json",
            [self.valid_page()],
        )

        page_index, results = validate_data.validate_extracted_pages()

        self.assertEqual(len(page_index), 1)
        self.assertTrue(any(status == "PASS" for _, status, _ in results))
        self.assertFalse(any(status == "FAIL" for _, status, _ in results))

    def test_missing_required_page_field_is_detected(self):
        page = self.valid_page()
        del page["pdf_page"]

        self.write_json(
            self.extracted_dir / "sample.json",
            [page],
        )

        _, results = validate_data.validate_extracted_pages()

        self.assertTrue(any(status == "FAIL" for _, status, _ in results))

    def test_invalid_page_number_is_detected(self):
        page = self.valid_page()
        page["pdf_page"] = 0

        self.write_json(
            self.extracted_dir / "sample.json",
            [page],
        )

        _, results = validate_data.validate_extracted_pages()

        self.assertTrue(any(status == "FAIL" for _, status, _ in results))

    def test_missing_chunk_source_page_is_detected(self):
        self.write_json(
            self.extracted_dir / "sample.json",
            [self.valid_page()],
        )

        chunk = self.valid_chunk()
        chunk["pdf_page"] = 2

        self.write_json(
            self.chunks_dir / "sample_chunks.json",
            [chunk],
        )

        page_index, _ = validate_data.validate_extracted_pages()
        results = validate_data.validate_chunks(page_index)

        self.assertTrue(any(status == "FAIL" for _, status, _ in results))

    def test_duplicate_chunk_id_is_detected(self):
        self.write_json(
            self.extracted_dir / "sample.json",
            [self.valid_page()],
        )

        first_chunk = self.valid_chunk()
        second_chunk = self.valid_chunk()
        second_chunk["chunk_number"] = 2

        self.write_json(
            self.chunks_dir / "sample_chunks.json",
            [first_chunk, second_chunk],
        )

        page_index, _ = validate_data.validate_extracted_pages()
        results = validate_data.validate_chunks(page_index)

        self.assertTrue(any(status == "FAIL" for _, status, _ in results))

    def test_malformed_json_is_reported(self):
        file_path = self.extracted_dir / "sample.json"
        file_path.write_text("{invalid json", encoding="utf-8")

        page_index, results = validate_data.validate_extracted_pages()

        self.assertEqual(page_index, {})
        self.assertTrue(any(status == "FAIL" for _, status, _ in results))


if __name__ == "__main__":
    unittest.main()
