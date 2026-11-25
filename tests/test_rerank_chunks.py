import unittest
from src.rerank_chunks import (
    normalize_text,
    technical_relevance_score,
    rerank_chunks,
)


class TestRerankChunks(unittest.TestCase):

    def test_normalize_text_ignores_case_and_extra_whitespace(self):
        result = normalize_text("  Spindle   VIBRATIONS  ")

        self.assertEqual(result, "spindle vibrations")

    def test_specific_technical_evidence_gets_higher_score(self):
        query = (
            "What should be checked when yarn tension varies "
            "between spindles?"
        )

        relevant_text = (
            "High variation of spinning tension between spindles. "
            "Spindle vibrations can cause tension peaks and yarn breaks."
        )

        unrelated_text = (
            "Ring spinning performance depends on the maximum load "
            "limit of rings and ring travelers."
        )

        relevant_score = technical_relevance_score(
            query,
            relevant_text,
        )
        unrelated_score = technical_relevance_score(
            query,
            unrelated_text,
        )

        self.assertGreater(relevant_score, unrelated_score)

    def test_reranking_preserves_similarity_and_source_metadata(self):
        results = [
            {
                "chunk_id": "general_chunk",
                "source_file": "bracker-manual.pdf",
                "pdf_page": 68,
                "similarity": 0.71,
                "text": (
                    "Ring spinning performance depends on the maximum "
                    "load limit of rings and ring travelers."
                ),
            },
            {
                "chunk_id": "tension_chunk",
                "source_file": "bracker-manual.pdf",
                "pdf_page": 76,
                "similarity": 0.63,
                "text": (
                    "High variation of spinning tension between spindles. "
                    "Spindle vibrations cause tension peaks and yarn breaks."
                ),
            },
        ]

        reranked = rerank_chunks(
            "What should be checked when yarn tension varies between spindles?",
            results,
        )

        self.assertEqual(reranked[0]["chunk_id"], "tension_chunk")
        self.assertEqual(reranked[0]["pdf_page"], 76)
        self.assertEqual(reranked[0]["similarity"], 0.63)
        self.assertIn("technical_relevance_score", reranked[0])

    def test_direct_technical_evidence_beats_higher_similarity_generic_text(self):
        query = (
            "What causes frequent yarn end breaks on a ring spinning "
            "machine, and which components should be inspected?"
        )

        results = [
            {
                "chunk_id": "generic_chunk",
                "source_file": "bracker-manual.pdf",
                "pdf_page": 68,
                "similarity": 0.85,
                "text": (
                    "Ring spinning performance depends on the maximum "
                    "load limit of rings and ring travelers."
                ),
            },
            {
                "chunk_id": "direct_evidence_chunk",
                "source_file": "bracker-manual.pdf",
                "pdf_page": 76,
                "similarity": 0.63,
                "text": (
                    "Causes of yarn breaks include worn-out rings and "
                    "yarn guide eyelets. Spindle and tube vibrations "
                    "result in tension peaks and yarn breaks."
                ),
            },
        ]

        reranked = rerank_chunks(query, results)

        self.assertEqual(
            reranked[0]["chunk_id"],
            "direct_evidence_chunk",
        )
        self.assertGreater(
            reranked[0]["technical_relevance_score"],
            reranked[1]["technical_relevance_score"],
        )

    def test_empty_query_is_rejected(self):
        with self.assertRaises(ValueError):
            rerank_chunks("   ", [])

    def test_input_results_are_not_modified(self):
        original = {
            "chunk_id": "test_chunk",
            "similarity": 0.5,
            "text": "Causes of yarn breaks.",
        }

        rerank_chunks("yarn breaks", [original])

        self.assertNotIn("technical_relevance_score", original)

    def test_spindle_bearing_relationship_gets_bonus(self):
        query = "What causes spindle vibration?"

        relevant_text = (
            "The spindle bearing should be in good condition "
            "to avoid spindle vibration."
        )

        ordinary_text = (
            "Spindle vibration may affect machine performance."
        )

        relevant_score = technical_relevance_score(
            query,
            relevant_text,
        )
        ordinary_score = technical_relevance_score(
            query,
            ordinary_text,
        )

        self.assertGreater(relevant_score, ordinary_score)

    def test_non_list_results_are_rejected(self):
        with self.assertRaises(ValueError):
            rerank_chunks("yarn breaks", "invalid results")

    def test_non_string_chunk_text_is_rejected(self):
        results = [
            {
                "chunk_id": "invalid_chunk",
                "similarity": 0.5,
                "text": None,
            }
        ]

        with self.assertRaises(ValueError):
            rerank_chunks("yarn breaks", results)

    def test_non_numeric_similarity_is_rejected(self):
        results = [
            {
                "chunk_id": "invalid_chunk",
                "similarity": "high",
                "text": "Causes of yarn breaks.",
            }
        ]

        with self.assertRaises(ValueError):
            rerank_chunks("yarn breaks", results)


if __name__ == "__main__":
    unittest.main()
