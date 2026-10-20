import unittest
from src.metadata import (
    ALLOWED_CLASSIFICATION_STATUSES,
    ALLOWED_CONTENT_TYPES,
    ALLOWED_EVIDENCE_TYPES,
    ALLOWED_MACHINE_CONTEXTS,
    DEFAULT_LIMITATIONS,
    create_metadata,
    looks_like_table_of_contents,
    suggest_content_type,
    suggest_evidence_type,
    suggest_machine_context,
    suggest_topic,
    validate_metadata,
)


class TestMetadataSchema(unittest.TestCase):

    def setUp(self):
        self.chunk = {
            "chunk_id": "manual_page_74_chunk_1",
            "source_file": "bracker-short-staple-manual-97333-en.pdf",
            "source_path": "data/raw/bracker/bracker-short-staple-manual-97333-en.pdf",
            "pdf_page": 74,
            "chunk_number": 1,
            "text": "Frequent yarn breaks may affect spinning performance.",
        }

    def test_metadata_preserves_existing_chunk_fields(self):
        metadata = create_metadata(self.chunk)

        for field in (
            "chunk_id",
            "source_file",
            "source_path",
            "pdf_page",
            "chunk_number",
            "text",
        ):
            self.assertEqual(metadata[field], self.chunk[field])

    def test_default_classification_is_conservative(self):
        metadata = create_metadata(self.chunk)

        self.assertEqual(metadata["content_type"], "unknown")
        self.assertEqual(metadata["machine_context"], "unknown")
        self.assertEqual(metadata["topic"], "yarn_breaks")
        self.assertEqual(metadata["evidence_type"], "unknown")
        self.assertEqual(metadata["classification_status"], "suggested")
        self.assertEqual(metadata["limitations"], DEFAULT_LIMITATIONS)
        
    def test_metadata_contains_all_required_fields(self):
        metadata = create_metadata(self.chunk)

        required_fields = {
            "chunk_id",
            "source_file",
            "source_path",
            "pdf_page",
            "chunk_number",
            "text",
            "content_type",
            "machine_context",
            "topic",
            "evidence_type",
            "classification_status",
            "limitations",
        }

        self.assertEqual(set(metadata.keys()), required_fields)

    def test_allowed_values_are_defined(self):
        self.assertIn("unknown", ALLOWED_CONTENT_TYPES)
        self.assertIn("unknown", ALLOWED_MACHINE_CONTEXTS)
        self.assertIn("unknown", ALLOWED_EVIDENCE_TYPES)
        self.assertIn("suggested", ALLOWED_CLASSIFICATION_STATUSES)
        self.assertIn("verified", ALLOWED_CLASSIFICATION_STATUSES)

    def test_valid_metadata_passes_validation(self):
        metadata = create_metadata(self.chunk)

        self.assertEqual(validate_metadata(metadata), [])

    def test_invalid_content_type_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["content_type"] = "made_up_type"

        errors = validate_metadata(metadata)

        self.assertTrue(any("content_type" in error for error in errors))

    def test_invalid_machine_context_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["machine_context"] = "unknown_machine"

        errors = validate_metadata(metadata)

        self.assertTrue(any("machine_context" in error for error in errors))

    def test_invalid_evidence_type_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["evidence_type"] = "guaranteed_cause"

        errors = validate_metadata(metadata)

        self.assertTrue(any("evidence_type" in error for error in errors))

    def test_invalid_classification_status_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["classification_status"] = "approved_automatically"

        errors = validate_metadata(metadata)

        self.assertTrue(
            any("classification_status" in error for error in errors)
        )

    def test_invalid_page_number_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["pdf_page"] = 0

        errors = validate_metadata(metadata)

        self.assertTrue(any("pdf_page" in error for error in errors))

    def test_empty_chunk_text_is_rejected(self):
        metadata = create_metadata(self.chunk)
        metadata["text"] = "   "

        errors = validate_metadata(metadata)

        self.assertTrue(any("text" in error for error in errors))

    def test_limitations_must_be_a_list(self):
        metadata = create_metadata(self.chunk)
        metadata["limitations"] = "uncertain_table"

        errors = validate_metadata(metadata)

        self.assertTrue(any("limitations" in error for error in errors))

        
    def test_yarn_break_text_gets_topic_suggestion(self):
        metadata = create_metadata(self.chunk)
        self.assertEqual(metadata["topic"], "yarn_breaks")

    def test_unknown_context_is_not_assumed_to_be_ring_spinning(self):
        metadata = create_metadata(self.chunk)
        self.assertEqual(metadata["machine_context"], "unknown")

    def test_classification_starts_as_unreviewed_suggestion(self):
        metadata = create_metadata(self.chunk)
        self.assertEqual(metadata["classification_status"], "suggested")

        
    def test_yarn_break_topic_is_suggested(self):
        self.assertEqual(
            suggest_topic("Frequent yarn breaks affect production."),
            "yarn_breaks",
        )

    def test_hairiness_topic_is_suggested(self):
        self.assertEqual(
            suggest_topic("The yarn hairiness value increased."),
            "hairiness",
        )

    def test_multiple_topics_remain_unknown(self):
        self.assertEqual(
            suggest_topic("Yarn breaks and hairiness were observed."),
            "unknown",
        )

    def test_explicit_ring_context_is_suggested(self):
        self.assertEqual(
            suggest_machine_context(
                "This section describes ring spinning."
            ),
            "ring_spinning",
        )

    def test_unmentioned_machine_context_remains_unknown(self):
        self.assertEqual(
            suggest_machine_context("Frequent yarn breaks were observed."),
            "unknown",
        )

    def test_conflicting_machine_context_remains_unknown(self):
        self.assertEqual(
            suggest_machine_context(
                "Ring spinning and rotor spinning are compared."
            ),
            "unknown",
        )

    def test_maintenance_evidence_is_suggested(self):
        self.assertEqual(
            suggest_evidence_type(
                "Regular lubrication is required."
            ),
            "maintenance_guidance",
        )

    def test_technical_explanation_type_is_suggested(self):
        self.assertEqual(
            suggest_content_type(
                "This technical passage explains how fiber properties "
                "influence yarn formation and spinning performance."
            ),
            "technical_explanation",
        )

    def test_classifier_does_not_mark_metadata_verified(self):
        metadata = create_metadata(self.chunk)

        self.assertEqual(metadata["classification_status"], "suggested")

    def test_combined_ring_and_rotor_context_remains_unknown(self):
         self.assertEqual(
        suggest_machine_context(
            "The study compares ring and rotor spinning systems."
        ),
        "unknown",
    )
    def test_flattened_table_of_contents_is_detected(self):
        text = (
            "06 Introduction 08 Ring Travelers "
            "09 Designation of the Ring Traveler Parts "
            "10 Finishing Treatments 12 Wire Cross Sections "
            "14 Traveler Delivery Program for T-Flange Rings "
            "16 Flange 1 18 Flange 2 "
            "20 Traveler Delivery Program for ORBIT Rings "
            "22 ORBIT SFB Rings 24 SU Rings "
            "26 Ring Traveler Weights"
        )

        self.assertTrue(looks_like_table_of_contents(text))

    def test_ordinary_technical_passage_is_not_table_of_contents(self):
        text = (
            "Ring spinning operates at 12000 rpm under normal conditions. "
            "The traveler may reach 18000 rpm depending on the spindle "
            "speed. Regular inspection is recommended after 24 hours "
            "of operation because wear can affect yarn quality."
        )

        self.assertFalse(looks_like_table_of_contents(text))




if __name__ == "__main__":
    unittest.main()
