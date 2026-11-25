import ast
import json
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock


def load_report_functions() -> dict[str, Any]:
    """Load actual diagnostic functions without importing Streamlit."""

    project_root = Path(__file__).resolve().parents[1]
    app_path = project_root / "app" / "app.py"

    source = app_path.read_text(encoding="utf-8")
    tree = ast.parse(source)

    required_functions = {
        "require_string",
        "require_string_list",
        "parse_json_response",
        "retrieve_diagnostic_evidence",
        "generate_diagnostic_report",
        "complete_diagnostic_analysis",
        "build_no_evidence_report",
        "validate_evidence_references",
        "validate_possible_cause",
    }

    required_constants = {
        "REPORT_PROMPT",
        "REQUIRED_CAUSE_FIELDS",
        "ALLOWED_ASSESSMENTS",
    }

    selected: list[ast.stmt] = []

    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            if node.name in required_functions:
                selected.append(node)

        elif isinstance(node, ast.Assign):
            assigned_names = {
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            }

            if assigned_names & required_constants:
                selected.append(node)

    found_functions = {
        node.name
        for node in selected
        if isinstance(node, ast.FunctionDef)
    }

    if found_functions != required_functions:
        raise RuntimeError(
            "Could not locate report functions: "
            f"{sorted(required_functions - found_functions)}"
        )

    found_constants = set()

    for node in selected:
        if isinstance(node, ast.Assign):
            found_constants.update(
                target.id
                for target in node.targets
                if isinstance(target, ast.Name)
            )

    if found_constants != required_constants:
        raise RuntimeError(
            "Could not locate report constants: "
            f"{sorted(required_constants - found_constants)}"
        )

    isolated_module = ast.Module(
        body=selected,
        type_ignores=[],
    )

    ast.fix_missing_locations(isolated_module)

    from src.evidence_validation import validate_retrieved_evidence

    namespace: dict[str, Any] = {
        "json": json,
        "validate_retrieved_evidence": validate_retrieved_evidence,
    }

    exec(
        compile(isolated_module, str(app_path), "exec"),
        namespace,
    )

    return namespace


class TestDiagnosticReport(unittest.TestCase):

    def setUp(self):
        self.functions = load_report_functions()

        self.client = MagicMock()
        self.functions["llm_client"] = self.client
        self.functions["LLM_MODEL"] = "test-model"

        self.evidence = [
            {
                "chunk_id": "chunk-001",
                "source_file": "spinning_manual.pdf",
                "pdf_page": 12,
                "text": "Technical passage about spindle vibration.",
            }
        ]

        self.result = {
            "symptoms": "Unusual vibration around the spindle.",
            "conversation_history": [
                {
                    "question": "When does the vibration occur?",
                    "answer": "During normal operation.",
                }
            ],
            "visual_analysis": {
                "image_description": "A spindle assembly.",
                "detected_components": ["spindle"],
                "visible_conditions": ["No obvious damage"],
                "possible_visual_abnormalities": [],
                "limitations": [],
            },
        }

    def valid_report(self):
        return {
            "inspection_summary": "Spindle vibration was reported.",
            "overall_assessment": "Further inspection is required.",
            "possible_causes": [
                {
                    "cause": "Possible spindle imbalance",
                    "assessment": "possible",
                    "reasoning": "The reported vibration warrants investigation.",
                    "supporting_evidence": ["chunk-001"],
                    "contradictory_evidence": [],
                    "missing_information": ["Vibration measurements"],
                    "recommended_inspection": "Arrange a safe inspection.",
                }
            ],
            "information_gaps": ["Vibration measurements"],
            "recommended_next_steps": ["Consult the machine manual."],
            "limitations": ["The fault is not confirmed."],
        }

    def set_response(self, report):
        self.client.chat.completions.create.return_value.choices[
            0
        ].message.content = json.dumps(report)

    def generate(self, evidence=None):
        if evidence is None:
            evidence = self.evidence

        return self.functions["generate_diagnostic_report"](
            self.result,
            evidence,
        )

    def retrieve(self, evidence):
        self.functions["build_retrieval_query"] = MagicMock(
            return_value="test retrieval query"
        )

        self.functions["retrieve_chunks"] = MagicMock(
            return_value=evidence
        )

        return self.functions["retrieve_diagnostic_evidence"](
            self.result
        )

    # ---------------------------------------------------------------
    # Retrieved evidence validation
    # ---------------------------------------------------------------

    def test_invalid_evidence_chunk_ids_are_rejected(self):

        invalid_ids = (None, "", "   ", True)

        for chunk_id in invalid_ids:

            with self.subTest(chunk_id=chunk_id):

                evidence = [
                    {
                        **self.evidence[0],
                        "chunk_id": chunk_id,
                    }
                ]

                with self.assertRaises(ValueError):
                    self.retrieve(evidence)

    def test_valid_evidence_chunk_id_is_trimmed(self):

        evidence = [
            {
                **self.evidence[0],
                "chunk_id": "  chunk-001  ",
            }
        ]

        # Isolate chunk ID validation from technical evidence filtering.
        self.functions["validate_retrieved_evidence"] = MagicMock(
            return_value={
                "accepted_evidence": evidence,
                "domain_status": "valid",
                "relevance_status": "relevant",
                "sufficiency_status": "sufficient",
                "sufficiency_reason": "Test validation.",
                "message": "Test evidence accepted.",
                "passage_assessments": [],
            }
        )

        retrieved = self.retrieve(evidence)

        self.assertEqual(
            retrieved[0]["chunk_id"],
            "chunk-001",
        )

    # ---------------------------------------------------------------
    # Diagnostic report validation
    # ---------------------------------------------------------------

    def test_no_evidence_returns_safe_report(self):
        report = self.generate(evidence=[])

        self.assertEqual(report["possible_causes"], [])
        self.assertIn("limitations", report)
        self.assertIn("information_gaps", report)

    def test_no_evidence_does_not_call_llm(self):
        self.generate(evidence=[])

        self.client.chat.completions.create.assert_not_called()

    def test_valid_report_is_accepted(self):
        self.set_response(self.valid_report())

        report = self.generate()

        self.assertEqual(
            report["possible_causes"][0]["cause"],
            "Possible spindle imbalance",
        )

        self.assertEqual(
            report["possible_causes"][0]["supporting_evidence"],
            ["chunk-001"],
        )

    def test_missing_report_field_is_rejected(self):
        report = self.valid_report()
        del report["inspection_summary"]
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_invalid_report_field_type_is_rejected(self):
        report = self.valid_report()
        report["information_gaps"] = "Not a list"
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_invalid_assessment_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["assessment"] = "confirmed"
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_unknown_evidence_reference_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["supporting_evidence"] = [
            "unknown-chunk"
        ]
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_boolean_evidence_reference_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["supporting_evidence"] = [True]
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_unknown_contradictory_evidence_reference_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["contradictory_evidence"] = [
            "unknown-chunk"
        ]
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_boolean_contradictory_evidence_reference_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["contradictory_evidence"] = [True]
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_valid_contradictory_evidence_reference_is_accepted(self):
        report = self.valid_report()
        report["possible_causes"][0]["contradictory_evidence"] = [
            "chunk-001"
        ]
        self.set_response(report)

        generated_report = self.generate()

        self.assertEqual(
            generated_report["possible_causes"][0]["contradictory_evidence"],
            ["chunk-001"],
        )

    def test_invalid_contradictory_evidence_type_is_rejected(self):
        report = self.valid_report()
        report["possible_causes"][0]["contradictory_evidence"] = (
            "chunk-001"
        )
        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()

    def test_technician_responses_are_passed_as_context(self):
        self.set_response(self.valid_report())

        self.generate()

        call_args = self.client.chat.completions.create.call_args
        user_message = call_args.kwargs["messages"][1]["content"]
        context = json.loads(user_message)

        self.assertEqual(
            context["technician_responses"],
            self.result["conversation_history"],
        )

        self.assertEqual(
            context["retrieved_technical_evidence"][0]["chunk_id"],
            "chunk-001",
        )

    def test_invalid_json_response_is_rejected(self):
        response = MagicMock()
        response.choices[0].message.content = "{invalid json"

        with self.assertRaises(ValueError):
            self.functions["parse_json_response"](
                response,
                "diagnostic reasoning",
            )

    def test_non_object_json_response_is_rejected(self):
        response = MagicMock()
        response.choices[0].message.content = json.dumps(
            ["not", "an object"]
        )

        with self.assertRaises(ValueError):
            self.functions["parse_json_response"](
                response,
                "diagnostic reasoning",
            )

    
    # ---------------------------------------------------------------
    # Complete diagnostic workflow
    # ---------------------------------------------------------------

    def test_complete_analysis_updates_result(self):

        evidence = self.evidence
        report = self.valid_report()

        self.functions["retrieve_diagnostic_evidence"] = MagicMock(
            return_value=evidence
        )

        self.functions["generate_diagnostic_report"] = MagicMock(
            return_value=report
        )

    def test_supported_cause_requires_supporting_evidence(self):
        report = self.valid_report()
        cause = report["possible_causes"][0]

        cause["assessment"] = "supported"
        cause["supporting_evidence"] = []

        self.set_response(report)

        with self.assertRaises(ValueError):
            self.generate()


if __name__ == "__main__":
    unittest.main()
