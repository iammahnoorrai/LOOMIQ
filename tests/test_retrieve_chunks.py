import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src import retrieve_chunks


class TestRetrieveChunks(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        index_dir = Path(self.temp_dir.name)

        self.embeddings_path = index_dir / "embeddings.npy"
        self.records_path = index_dir / "records.json"
        self.info_path = index_dir / "index_info.json"

        # Two simple normalized vectors for predictable ranking.
        embeddings = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
            ],
            dtype=np.float32,
        )
        np.save(self.embeddings_path, embeddings)

        self.records = [
            {
                "chunk_id": "bracker_page_75_chunk_1",
                "source_file": "bracker-manual.pdf",
                "pdf_page": 75,
                "chunk_number": 1,
                "text": "Causes of yarn breaks during spinning.",
            },
            {
                "chunk_id": "rieter_page_10_chunk_1",
                "source_file": "rieter-manual.pdf",
                "pdf_page": 10,
                "chunk_number": 1,
                "text": "Information about fibre processing.",
            },
        ]

        self.records_path.write_text(
            json.dumps(self.records),
            encoding="utf-8",
        )

        self.info_path.write_text(
            json.dumps(
                {
                    "model_name": "test-model",
                    "embedding_dimension": 2,
                    "embedding_count": 2,
                    "normalized": True,
                    "similarity_metric": "cosine_similarity",
                }
            ),
            encoding="utf-8",
        )

        self.path_patches = [
            patch.object(
                retrieve_chunks, "EMBEDDINGS_PATH", self.embeddings_path
            ),
            patch.object(
                retrieve_chunks, "RECORDS_PATH", self.records_path
            ),
            patch.object(
                retrieve_chunks, "INFO_PATH", self.info_path
            ),
        ]

        for patcher in self.path_patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    @patch("src.retrieve_chunks.SentenceTransformer")
    def test_relevant_chunk_is_ranked_first(self, mock_model_class):
        mock_model = mock_model_class.return_value
        mock_model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        results = retrieve_chunks.retrieve_chunks(
            "What causes yarn breaks?",
            top_k=2,
        )

        self.assertEqual(len(results), 2)
        self.assertEqual(
            results[0]["chunk_id"],
            "bracker_page_75_chunk_1",
        )
        self.assertGreater(
            results[0]["similarity"],
            results[1]["similarity"],
        )

    @patch("src.retrieve_chunks.SentenceTransformer")
    def test_source_metadata_is_preserved(self, mock_model_class):
        mock_model = mock_model_class.return_value
        mock_model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        results = retrieve_chunks.retrieve_chunks(
            "yarn breaks",
            top_k=1,
        )

        result = results[0]
        self.assertEqual(result["source_file"], "bracker-manual.pdf")
        self.assertEqual(result["pdf_page"], 75)
        self.assertEqual(
            result["chunk_id"],
            "bracker_page_75_chunk_1",
        )
        self.assertIn("yarn breaks", result["text"])


    @patch("src.retrieve_chunks.rerank_chunks")
    @patch("src.retrieve_chunks.SentenceTransformer")
    def test_reranking_is_applied_when_enabled(
        self, mock_model_class, mock_rerank
    ):
        mock_model = mock_model_class.return_value
        mock_model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        mock_rerank.side_effect = lambda query, results: list(reversed(results))

        results = retrieve_chunks.retrieve_chunks(
            "What causes yarn breaks?",
            top_k=1,
            rerank=True,
        )

        mock_rerank.assert_called_once()
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["chunk_id"],
            "rieter_page_10_chunk_1",
        )

    @patch("src.retrieve_chunks.rerank_chunks")
    @patch("src.retrieve_chunks.SentenceTransformer")
    def test_reranking_is_not_applied_by_default(
        self, mock_model_class, mock_rerank
    ):
        mock_model = mock_model_class.return_value
        mock_model.encode.return_value = np.array(
            [[1.0, 0.0]],
            dtype=np.float32,
        )

        results = retrieve_chunks.retrieve_chunks(
            "What causes yarn breaks?",
            top_k=1,
        )

        mock_rerank.assert_not_called()
        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0]["chunk_id"],
            "bracker_page_75_chunk_1",
        )


    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            retrieve_chunks.retrieve_chunks("   ")

    def test_invalid_top_k_is_rejected(self):
        with self.assertRaises(ValueError):
            retrieve_chunks.retrieve_chunks(
                "What causes yarn breaks?",
                top_k=0,
            )


if __name__ == "__main__":
    unittest.main()
