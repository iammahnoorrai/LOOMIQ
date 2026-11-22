import unittest

from src.query_normalization import normalize_query


class TestQueryNormalization(unittest.TestCase):

    def test_corrects_common_typos(self):
        self.assertEqual(normalize_query("yran"), "yarn")
        self.assertEqual(normalize_query("spining"), "spinning")
        self.assertEqual(normalize_query("amchines"), "machines")
        self.assertEqual(normalize_query("acccessive"), "excessive")
        self.assertEqual(normalize_query("acessive"), "excessive")

    def test_corrects_multiple_typos_in_sentence(self):
        query = "why yran breaks in ring spining amchines?"
        expected = "why yarn breaks in ring spinning machines?"
        self.assertEqual(normalize_query(query), expected)

    def test_preserves_valid_technical_terms(self):
        query = "excessive spindle vibration"
        self.assertEqual(normalize_query(query), query)

    def test_preserves_unknown_words(self):
        query = "Comforspin machine vibration"
        self.assertEqual(normalize_query(query), query)

    def test_preserves_punctuation(self):
        query = "What causes acessive spindle vibration?"
        expected = "What causes excessive spindle vibration?"
        self.assertEqual(normalize_query(query), expected)

    def test_strips_outer_whitespace(self):
        self.assertEqual(normalize_query("  yran breaks  "), "yarn breaks")

    def test_handles_empty_and_invalid_inputs(self):
        self.assertEqual(normalize_query(""), "")
        self.assertEqual(normalize_query("   "), "")
        self.assertEqual(normalize_query(None), "")


if __name__ == "__main__":
    unittest.main()
