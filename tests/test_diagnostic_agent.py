import json
import unittest
from unittest.mock import MagicMock

from src.diagnostic_agent import generate_next_question


class TestDiagnosticAgent(unittest.TestCase):

    def setUp(self):
        self.client = MagicMock()
        self.model = "test-model"

        # Simulate a successful OpenAI-compatible API response.
        self.client.chat.completions.create.return_value.choices[
            0
        ].finish_reason = "stop"

        self.symptoms = "Unusual vibration around the spindle."

        self.visual_analysis = {
            "image_description": "A spindle assembly.",
            "detected_components": ["spindle"],
            "visible_conditions": ["No obvious damage"],
            "possible_visual_abnormalities": [],
            "limitations": [],
        }

    def set_response(self, result):
        self.client.chat.completions.create.return_value.choices[
            0
        ].message.content = json.dumps(result)

    def valid_response(self, status="continue"):
        if status == "continue":
            return {
                "status": "continue",
                "next_question": {
                    "question": "Is the vibration present during normal operation?",
                    "reason": "This helps establish when the vibration occurs.",
                },
                "reason": "More information is needed.",
                "information_gaps": ["Operating conditions"],
            }

        return {
            "status": status,
            "next_question": None,
            "reason": "The available information supports this decision.",
            "information_gaps": [],
        }

    def test_empty_symptoms_are_rejected(self):
        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                "   ",
                self.visual_analysis,
            )

    def test_invalid_visual_analysis_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                [],
            )

    def test_invalid_maximum_questions_is_rejected(self):
        for limit in (0, 4):
            with self.subTest(limit=limit):
                with self.assertRaises(ValueError):
                    generate_next_question(
                        self.client,
                        self.model,
                        self.symptoms,
                        self.visual_analysis,
                        max_questions=limit,
                    )

    def test_invalid_conversation_history_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
                conversation_history=["invalid"],
            )

    def test_empty_question_in_history_is_rejected(self):
        history = [{"question": "  ", "answer": "Yes"}]

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
                conversation_history=history,
            )

    def test_exceeding_question_limit_is_rejected(self):
        history = [
            {"question": f"Question {i}", "answer": f"Answer {i}"}
            for i in range(4)
        ]

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
                conversation_history=history,
            )

    def test_three_questions_trigger_retrieval_without_api_call(self):
        history = [
            {"question": f"Question {i}", "answer": f"Answer {i}"}
            for i in range(3)
        ]

        result = generate_next_question(
            self.client,
            self.model,
            self.symptoms,
            self.visual_analysis,
            conversation_history=history,
        )

        self.assertEqual(result["status"], "ready_for_retrieval")
        self.assertIsNone(result["next_question"])
        self.client.chat.completions.create.assert_not_called()

    def test_continue_returns_one_question(self):
        self.set_response(self.valid_response("continue"))

        result = generate_next_question(
            self.client,
            self.model,
            self.symptoms,
            self.visual_analysis,
        )

        self.assertEqual(result["status"], "continue")
        self.assertIsInstance(result["next_question"], dict)
        self.assertTrue(result["next_question"]["question"])
        self.assertTrue(result["next_question"]["reason"])

    def test_ready_for_retrieval_stops_questioning(self):
        self.set_response(self.valid_response("ready_for_retrieval"))

        result = generate_next_question(
            self.client,
            self.model,
            self.symptoms,
            self.visual_analysis,
        )

        self.assertEqual(result["status"], "ready_for_retrieval")
        self.assertIsNone(result["next_question"])

    def test_escalate_stops_questioning(self):
        self.set_response(self.valid_response("escalate"))

        result = generate_next_question(
            self.client,
            self.model,
            self.symptoms,
            self.visual_analysis,
        )

        self.assertEqual(result["status"], "escalate")
        self.assertIsNone(result["next_question"])

    def test_repeated_question_is_rejected(self):
        history = [
            {
                "question": "Is the vibration present during normal operation?",
                "answer": "Yes",
            }
        ]

        self.set_response(self.valid_response("continue"))

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
                conversation_history=history,
            )

    def test_invalid_status_is_rejected(self):
        response = self.valid_response()
        response["status"] = "unknown"
        self.set_response(response)

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
            )

    def test_invalid_information_gaps_are_rejected(self):
        response = self.valid_response()
        response["information_gaps"] = "Not a list"
        self.set_response(response)

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
            )

    def test_missing_next_question_is_rejected(self):
        response = self.valid_response()
        response["next_question"] = None
        self.set_response(response)

        with self.assertRaises(ValueError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
            )

    def test_invalid_json_is_rejected(self):
        self.client.chat.completions.create.return_value.choices[
            0
        ].message.content = "{invalid json"

        with self.assertRaises(json.JSONDecodeError):
            generate_next_question(
                self.client,
                self.model,
                self.symptoms,
                self.visual_analysis,
            )


if __name__ == "__main__":
    unittest.main()
