import unittest

from src import evidence_validation


class TestDomainValidation(unittest.TestCase):

    def test_specific_spindle_diagnostic_is_in_domain(self):
        result = evidence_validation.classify_domain(
            "What causes excessive spindle vibration?"
        )
        self.assertEqual(result["status"], "in_domain")

    def test_generic_yarn_quality_question_is_uncertain(self):
        result = evidence_validation.classify_domain(
            "How can yarn quality be improved?"
        )
        self.assertEqual(result["status"], "uncertain")

    def test_generic_textile_production_question_is_uncertain(self):
        result = evidence_validation.classify_domain(
            "How does textile production work?"
        )
        self.assertEqual(result["status"], "uncertain")

    def test_ambiguous_bearing_vibration_is_uncertain(self):
        result = evidence_validation.classify_domain(
            "Why does a bearing vibrate?"
        )
        self.assertEqual(result["status"], "uncertain")

    def test_unrelated_quantum_topic_is_out_of_domain(self):
        result = evidence_validation.classify_domain(
            "Explain quantum theory."
        )
        self.assertEqual(result["status"], "out_of_domain")


class TestPassageRelevance(unittest.TestCase):

    def test_requested_concepts_in_same_sentence_are_relevant(self):
        result = evidence_validation.assess_passage_relevance(
            "What causes spindle vibration?",
            "Spindle vibration may result from incorrect alignment."
        )
        self.assertEqual(result["status"], "relevant")

    def test_requested_concepts_in_separate_sentences_are_partial(self):
        result = evidence_validation.assess_passage_relevance(
            "What causes spindle vibration?",
            "The spindle is part of the machine. Excessive vibration "
            "can affect machine operation."
        )
        self.assertEqual(result["status"], "partially_relevant")

    def test_vibration_without_spindle_context_is_partial(self):
        result = evidence_validation.assess_passage_relevance(
            "What causes spindle vibration?",
            "Excessive vibration can affect machine operation."
        )
        self.assertEqual(result["status"], "partially_relevant")

    def test_spindle_without_vibration_context_is_partial(self):
        result = evidence_validation.assess_passage_relevance(
            "What causes spindle vibration?",
            "The spindle is an important component of the machine."
        )
        self.assertEqual(result["status"], "partially_relevant")


class TestEvidenceSufficiency(unittest.TestCase):

    def test_unrelated_operating_hours_number_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How often should a ring frame bearing be replaced?",
            [{"text": "The machine operates for 8 hours daily."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_unrelated_generic_interval_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How often should a ring frame bearing be replaced?",
            [{"text": "Inspect the machine every 12 months."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_bearing_interval_without_ring_context_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How often should a ring frame bearing be replaced?",
            [{"text": "The bearing should be replaced every 12 months."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_complete_component_and_replacement_interval_is_sufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How often should a ring frame bearing be replaced?",
            [{"text": "The ring frame bearing should be replaced every 12 months."}]
        )
        self.assertEqual(result["status"], "sufficient")

    def test_positive_causal_statement_is_sufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            [{"text": "Spindle vibration may be caused by incorrect alignment."}]
        )
        self.assertEqual(result["status"], "sufficient")


    def test_effects_of_spindle_vibration_are_not_accepted_as_its_causes(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            [{"text": "Spindle vibration causes tension peaks and yarn breaks."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_active_causal_statement_identifies_cause_correctly(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            [{"text": "Incorrect alignment causes spindle vibration."}]
        )
        self.assertEqual(result["status"], "sufficient")


    def test_causes_of_yarn_hairiness_heading_is_not_spindle_cause_evidence(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "tell me cause of acessesive spindle vibration",
            [{
                "text": (
                    "Hairiness Yarn hairiness Yarn hairiness is a property "
                    "whereby the body of the yarn has an excessive amount "
                    "of long hair protruding out of it. 78 Causes of yarn "
                    "hairiness Ring condition Rough and uneven surfaces "
                    "prevent smooth running behavior of the ring traveler "
                    "Replace rings Corrective action Uneven yarn tension "
                    "Incorrect ring centering Poorly centered thread guides, "
                    "anti-balloon rings or damaged parts Crooked tubes "
                    "Spindle vibrations Recenter all elements Replace all "
                    "damaged parts Replace tubes Replace spindles"
                )
            }]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_negated_causal_statement_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            [{"text": "Spindle vibration is not caused by incorrect alignment."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_unrelated_causal_statement_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            [{"text": "Incorrect alignment causes excessive yarn hairiness."}]
        )
        self.assertEqual(result["status"], "insufficient")

    def test_relevant_traveller_inspection_procedure_is_sufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How should traveller wear be inspected?",
            [{"text": "Inspect the traveller regularly for signs of wear."}]
        )
        self.assertEqual(result["status"], "sufficient")

    def test_unrelated_maintenance_action_is_insufficient(self):
        result = evidence_validation.assess_evidence_sufficiency(
            "How should spindle vibration be inspected?",
            [{"text": "Inspect the traveller regularly for signs of wear."}]
        )
        self.assertEqual(result["status"], "insufficient")


class TestRetrievedEvidenceValidation(unittest.TestCase):

    def test_full_validation_accepts_relevant_sufficient_evidence(self):
        evidence = [
            {
                "chunk_id": "test_chunk_001",
                "text": (
                    "Spindle vibration may be caused by incorrect alignment."
                ),
            }
        ]

        result = evidence_validation.validate_retrieved_evidence(
            "What causes spindle vibration?",
            evidence,
        )

        self.assertEqual(result["domain_status"], "in_domain")
        self.assertEqual(result["relevance_status"], "relevant")
        self.assertEqual(result["sufficiency_status"], "sufficient")
        self.assertEqual(len(result["accepted_evidence"]), 1)
        self.assertEqual(len(result["rejected_evidence"]), 0)


class TestEvidenceValidationEdgeCases(unittest.TestCase):

    def test_separate_chunks_are_not_combined_for_causal_sufficiency(self):
        evidence = [
            {"text": "Spindle vibration"},
            {"text": "may be caused by incorrect alignment."},
        ]

        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            evidence,
        )

        self.assertEqual(result["status"], "insufficient")

    def test_non_list_evidence_does_not_raise_an_error(self):
        result = evidence_validation.validate_retrieved_evidence(
            "What causes spindle vibration?",
            123,
        )

        self.assertEqual(result["domain_status"], "in_domain")
        self.assertEqual(result["relevance_status"], "irrelevant")
        self.assertEqual(result["sufficiency_status"], "insufficient")
        self.assertEqual(result["accepted_evidence"], [])


class TestEvidenceValidationEdgeCases(unittest.TestCase):

    def test_separate_chunks_are_not_combined_for_causal_sufficiency(self):
        evidence = [
            {"text": "Spindle vibration"},
            {"text": "may be caused by incorrect alignment."},
        ]

        result = evidence_validation.assess_evidence_sufficiency(
            "What causes spindle vibration?",
            evidence,
        )

        self.assertEqual(result["status"], "insufficient")

    def test_non_list_evidence_does_not_raise_an_error(self):
        result = evidence_validation.validate_retrieved_evidence(
            "What causes spindle vibration?",
            123,
        )

        self.assertEqual(result["domain_status"], "in_domain")
        self.assertEqual(result["relevance_status"], "irrelevant")
        self.assertEqual(result["sufficiency_status"], "insufficient")
        self.assertEqual(result["accepted_evidence"], [])


if __name__ == "__main__":
    unittest.main()
