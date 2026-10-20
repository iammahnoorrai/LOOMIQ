
import unittest

from src.chunk_text import (
    split_text,
    is_non_informative_text,
    CHUNK_SIZE,
)


class TestSplitText(unittest.TestCase):

    def test_empty_text_returns_no_chunks(self):
        self.assertEqual(split_text(""), [])

    def test_whitespace_only_returns_no_chunks(self):
        self.assertEqual(split_text("   \n\t "), [])

    def test_short_text_returns_one_chunk(self):
        text = "This is a short technical sentence."

        chunks = split_text(text)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0], text)

    def test_long_text_creates_multiple_chunks(self):
        text = "technical information " * 100

        chunks = split_text(text)

        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(chunks))

    def test_chunks_do_not_exceed_configured_size(self):
        text = "technical information " * 100

        chunks = split_text(text)

        self.assertTrue(
            all(len(chunk) <= CHUNK_SIZE for chunk in chunks)
        )

    def test_adjacent_chunks_overlap(self):
        text = "technical information " * 100

        chunks = split_text(text)

        self.assertGreater(len(chunks), 1)

        for previous, current in zip(chunks, chunks[1:]):
            overlap_found = any(
                previous.endswith(current[:length])
                for length in range(1, min(150, len(current)) + 1)
            )

            self.assertTrue(
                overlap_found,
                "Adjacent chunks should share overlapping text."
            )


class TestNonInformativeText(unittest.TestCase):

    def test_page_number_is_non_informative(self):
        self.assertTrue(is_non_informative_text("147"))

    def test_dots_are_non_informative(self):
        self.assertTrue(is_non_informative_text("....."))

    def test_page_number_with_notes_is_non_informative(self):
        self.assertTrue(is_non_informative_text("105 Notes"))

    def test_technical_text_is_preserved(self):
        self.assertFalse(
            is_non_informative_text(
                "Excessive traveler wear may affect yarn quality."
            )
        )

    def test_tool_label_is_preserved(self):
        self.assertFalse(
            is_non_informative_text("BERKOL multigrinder MGLQ")
        )

    def test_short_text_is_not_automatically_rejected(self):
        self.assertFalse(
            is_non_informative_text("Inspect the traveler.")
        )


if __name__ == "__main__":
    unittest.main()
