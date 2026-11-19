import sys
import os
import base64
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI


# -------------------------------------------------------------------
# Project configuration
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.retrieve_chunks import retrieve_chunks
from src.diagnostic_agent import generate_next_question


# -------------------------------------------------------------------
# Azure AI Foundry configuration
# -------------------------------------------------------------------

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_MODEL: str = os.getenv(
    "AZURE_OPENAI_MODEL_NAME", ""
).strip()
if not AZURE_ENDPOINT:
    raise ValueError("AZURE_OPENAI_ENDPOINT is missing from .env")

if not AZURE_API_KEY:
    raise ValueError("AZURE_OPENAI_API_KEY is missing from .env")

if not AZURE_MODEL:
    raise ValueError("AZURE_OPENAI_MODEL_NAME is missing from .env")

azure_client = OpenAI(
    base_url=AZURE_ENDPOINT,
    api_key=AZURE_API_KEY,
)


# -------------------------------------------------------------------
# General validation helpers
# -------------------------------------------------------------------

def require_string(value, field_name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")

    return value.strip()


def require_string_list(value, field_name):
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list.")

    if not all(isinstance(item, str) for item in value):
        raise ValueError(f"{field_name} must contain only strings.")

    return [item.strip() for item in value if item.strip()]


def parse_json_response(response, description):
    content = response.choices[0].message.content

    if not content:
        raise ValueError(
            f"Azure returned an empty {description} response."
        )

    try:
        result = json.loads(content)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Azure returned invalid JSON for {description}."
        ) from exc

    if not isinstance(result, dict):
        raise ValueError(
            f"The {description} response must be a JSON object."
        )

    return result


# -------------------------------------------------------------------
# Stage 1: Image analysis
# -------------------------------------------------------------------

def analyze_machine_image(image_bytes, image_type):

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    response = azure_client.chat.completions.create(
        model=AZURE_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are a visual inspection assistant specialising in ring-spinning machinery.

Determine whether the uploaded photograph is suitable for
ring-spinning equipment diagnostics.

Use exactly one image_status:

- relevant: identifiable ring-spinning machinery or a relevant component.
- unrelated: clearly unrelated to ring-spinning machinery.
- unclear: potentially relevant, but equipment identity is uncertain.
- insufficient: image quality prevents meaningful assessment.

IMPORTANT RULES:

- Damaged ring-spinning machinery is still relevant.
- Do not classify damaged equipment as unrelated merely because it is damaged.
- Do not assume all textile machinery is ring-spinning machinery.
- Describe only components that are actually visible.
- Separate observable conditions from possible abnormalities.
- Never claim a definitive mechanical diagnosis.
- Do not infer machine condition from reported symptoms.
- Do not invent components, damage or abnormalities.
- If no abnormality is visible, return an empty abnormalities list.

Return valid JSON only:

{
  "image_status": "relevant",
  "confidence": 0.90,
  "image_description": "Description of the photograph",
  "detected_components": [],
  "visible_conditions": [],
  "possible_visual_abnormalities": [],
  "limitations": [],
  "reason": "Explanation of the classification"
}

Confidence must be between 0 and 1.
All list fields must contain strings.
"""
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Inspect this photograph. Identify relevant "
                            "equipment, visible components, observable "
                            "conditions and possible abnormalities."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": (
                                f"data:{image_type};base64,{encoded_image}"
                            )
                        },
                    },
                ],
            },
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=700,
    )

    result = parse_json_response(response, "image analysis")

    required_fields = {
        "image_status",
        "confidence",
        "image_description",
        "detected_components",
        "visible_conditions",
        "possible_visual_abnormalities",
        "limitations",
        "reason",
    }

    missing_fields = required_fields - result.keys()

    if missing_fields:
        raise ValueError(
            f"Image analysis is missing fields: {sorted(missing_fields)}"
        )

    allowed_statuses = {
        "relevant",
        "unrelated",
        "unclear",
        "insufficient",
    }

    if result["image_status"] not in allowed_statuses:
        raise ValueError("Azure returned an invalid image classification.")

    confidence = result["confidence"]

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 <= confidence <= 1
    ):
        raise ValueError(
            "Image-analysis confidence must be between 0 and 1."
        )

    for field in ["image_description", "reason"]:
        require_string(result[field], field)

    list_fields = [
        "detected_components",
        "visible_conditions",
        "possible_visual_abnormalities",
        "limitations",
    ]

    for field in list_fields:
        result[field] = require_string_list(result[field], field)

    result["confidence"] = float(confidence)

    return result


# -------------------------------------------------------------------
# Stage 2: Adaptive diagnostic questioning
# -------------------------------------------------------------------

def build_retrieval_query(result):

    visual = result["visual_analysis"]

    visual_context = "\n".join([
        visual["image_description"],
        *visual["detected_components"],
        *visual["visible_conditions"],
        *visual["possible_visual_abnormalities"],
    ])

    answer_context = "\n".join(
        f"Question: {item['question']}\n"
        f"Answer: {item['answer']}"
        for item in result["conversation_history"]
    )

    return (
        f"Reported symptoms:\n{result['symptoms']}\n\n"
        f"Visual findings:\n{visual_context}\n\n"
        f"Technician observations:\n{answer_context}"
    )


# -------------------------------------------------------------------
# Stage 3: Evidence retrieval
# -------------------------------------------------------------------

def retrieve_diagnostic_evidence(result):

    query = build_retrieval_query(result)

    evidence = retrieve_chunks(
        query=query,
        top_k=5,
        rerank=True,
    )

    if not isinstance(evidence, list):
        raise ValueError("Retrieval must return a list of evidence records.")

    for item in evidence:

        if not isinstance(item, dict):
            raise ValueError("Invalid evidence record returned by retrieval.")

        if "chunk_id" not in item or "text" not in item:
            raise ValueError(
                "A retrieved passage is missing its chunk ID or text."
            )

        require_string(item["text"], "Retrieved evidence text")

    return evidence


# -------------------------------------------------------------------
# Stage 4 and 5: Diagnostic reasoning and report generation
# -------------------------------------------------------------------

def generate_diagnostic_report(result, evidence):

    # Without technical evidence, do not invent possible causes.
    if not evidence:

        return {
            "inspection_summary": (
                "The reported symptoms and visual observations were "
                "recorded, but no relevant technical passages were retrieved."
            ),
            "overall_assessment": (
                "Insufficient technical evidence is available to support "
                "a reliable fault assessment."
            ),
            "possible_causes": [],
            "information_gaps": [
                "Relevant technical documentation was not retrieved.",
                "Further machine observations or measurements may be required.",
            ],
            "recommended_next_steps": [
                "Review the reported symptoms and visual observations.",
                "Consult the appropriate machine technical documentation.",
                "Obtain additional measurements before identifying a fault.",
            ],
            "limitations": [
                "No relevant technical passages were available.",
                "Visual observations do not independently establish a mechanical fault.",
            ],
        }

    evidence_context = []

    for item in evidence:

        evidence_context.append({
            "chunk_id": str(item["chunk_id"]),
            "source_file": item.get("source_file", "Unknown"),
            "pdf_page": item.get("pdf_page"),
            "text": item["text"],
        })

    conversation = result["conversation_history"]
    visual = result["visual_analysis"]

    context = {
        "reported_symptoms": result["symptoms"],
        "visual_observations": {
            "image_description": visual["image_description"],
            "detected_components": visual["detected_components"],
            "visible_conditions": visual["visible_conditions"],
            "possible_visual_abnormalities": (
                visual["possible_visual_abnormalities"]
            ),
            "limitations": visual["limitations"],
        },
        "technician_responses": conversation,
        "retrieved_technical_evidence": evidence_context,
    }

    response = azure_client.chat.completions.create(
        model=AZURE_MODEL,
        messages=[
            {
                "role": "system",
                "content": """
You are Loomiq's evidence-based diagnostic reasoning and
technical report agent specialising in ring-spinning machinery.

Analyse the inspection context and produce a structured
diagnostic report.

YOUR RESPONSIBILITIES:

1. Compare reported symptoms with visual observations.
2. Analyse technician answers and their diagnostic implications.
3. Evaluate the retrieved technical passages.
4. Identify possible causes only when supported by the available evidence.
5. Distinguish supporting evidence from contradictory evidence.
6. Identify information that is still missing.
7. Recommend safe, practical next inspection steps.
8. Explain uncertainty and limitations.

STRICT EVIDENCE RULES:

- Use only the supplied technical passages as technical evidence.
- Do not invent technical references, source names, page numbers or chunk IDs.
- Every evidence reference must use an exact supplied chunk_id.
- Do not treat semantic similarity as diagnostic probability.
- Do not interpret the AI image confidence as fault probability.
- Do not present a possible cause as a confirmed fault.
- Do not invent machine readings, operating thresholds or measurements.
- If evidence is weak or contradictory, explain that clearly.
- If no cause can be supported, return an empty possible_causes list.
- Never recommend touching, adjusting or inspecting moving machinery.
- Recommend that inspections requiring access to machine components
  be performed by qualified personnel using appropriate safety procedures.

ASSESSMENT VALUES:

Use one of these values for each possible cause:

- supported: the available evidence provides meaningful support.
- possible: the cause is plausible but important evidence is missing.
- weakly_supported: only limited evidence supports the possibility.
- insufficient_evidence: the available evidence cannot establish it.

Do not assign numerical diagnostic probabilities.

RETURN VALID JSON ONLY:

{
  "inspection_summary": "Concise inspection summary",
  "overall_assessment": "Evidence-based overall assessment",
  "possible_causes": [
    {
      "cause": "Possible cause",
      "assessment": "possible",
      "reasoning": "Why this possibility is being considered",
      "supporting_evidence": ["exact_chunk_id"],
      "contradictory_evidence": [],
      "missing_information": [
        "Information still needed"
      ],
      "recommended_inspection": "Safe next inspection"
    }
  ],
  "information_gaps": [
    "Important unresolved information"
  ],
  "recommended_next_steps": [
    "Practical next step"
  ],
  "limitations": [
    "Limitation of this assessment"
  ]
}

All text values must be strings.
All list fields must be lists.
Evidence references must use exact supplied chunk IDs.
Do not create a cause merely to fill the list.
"""
            },
            {
                "role": "user",
                "content": json.dumps(context),
            },
        ],
        response_format={"type": "json_object"},
        max_completion_tokens=1800,
    )

    report = parse_json_response(response, "diagnostic reasoning")

    required_fields = {
        "inspection_summary",
        "overall_assessment",
        "possible_causes",
        "information_gaps",
        "recommended_next_steps",
        "limitations",
    }

    missing_fields = required_fields - report.keys()

    if missing_fields:
        raise ValueError(
            f"Diagnostic report is missing fields: {sorted(missing_fields)}"
        )

    report["inspection_summary"] = require_string(
        report["inspection_summary"],
        "Inspection summary",
    )

    report["overall_assessment"] = require_string(
        report["overall_assessment"],
        "Overall assessment",
    )

    report["information_gaps"] = require_string_list(
        report["information_gaps"],
        "Information gaps",
    )

    report["recommended_next_steps"] = require_string_list(
        report["recommended_next_steps"],
        "Recommended next steps",
    )

    report["limitations"] = require_string_list(
        report["limitations"],
        "Limitations",
    )

    if not isinstance(report["possible_causes"], list):
        raise ValueError("Possible causes must be a list.")

    allowed_assessments = {
        "supported",
        "possible",
        "weakly_supported",
        "insufficient_evidence",
    }

    available_chunk_ids = {
        str(item["chunk_id"])
        for item in evidence
    }

    validated_causes = []

    for cause in report["possible_causes"]:

        if not isinstance(cause, dict):
            raise ValueError("Invalid possible-cause record.")

        required_cause_fields = {
            "cause",
            "assessment",
            "reasoning",
            "supporting_evidence",
            "contradictory_evidence",
            "missing_information",
            "recommended_inspection",
        }

        if required_cause_fields - cause.keys():
            raise ValueError("A possible cause is missing required fields.")

        cause["cause"] = require_string(cause["cause"], "Possible cause")

        cause["assessment"] = require_string(
            cause["assessment"],
            "Cause assessment",
        )

        if cause["assessment"] not in allowed_assessments:
            raise ValueError("Invalid possible-cause assessment.")

        cause["reasoning"] = require_string(
            cause["reasoning"],
            "Cause reasoning",
        )

        cause["recommended_inspection"] = require_string(
            cause["recommended_inspection"],
            "Recommended inspection",
        )

        for field in [
            "supporting_evidence",
            "contradictory_evidence",
        ]:

            references = cause[field]

            if not isinstance(references, list):
                raise ValueError(f"{field} must be a list.")

            if not all(
                isinstance(reference, (str, int))
                and not isinstance(reference, bool)
                for reference in references
            ):
                raise ValueError(f"{field} contains an invalid reference.")

            references = [str(reference) for reference in references]

            unknown_references = (
                set(references) - available_chunk_ids
            )

            if unknown_references:
                raise ValueError(
                    "The report referenced evidence that was not retrieved: "
                    f"{sorted(unknown_references)}"
                )

            cause[field] = references

        cause["missing_information"] = require_string_list(
            cause["missing_information"],
            "Cause missing information",
        )

        validated_causes.append(cause)

    report["possible_causes"] = validated_causes

    return report


# -------------------------------------------------------------------
# Complete retrieval, reasoning and report workflow
# -------------------------------------------------------------------

def complete_diagnostic_analysis(result):

    evidence = retrieve_diagnostic_evidence(result)

    report = generate_diagnostic_report(
        result=result,
        evidence=evidence,
    )

    result["evidence"] = evidence
    result["report"] = report
    result["stage"] = "report"

    return result


# -------------------------------------------------------------------
# Streamlit configuration
# -------------------------------------------------------------------

st.set_page_config(
    page_title="Loomiq | Equipment Diagnostics",
    page_icon="🧵",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# -------------------------------------------------------------------
# Session state
# -------------------------------------------------------------------

DEFAULT_STATE = {
    "diagnostic_result": None,
    "conversation_history": [],
    "current_question": None,
}

for key, default_value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = default_value


# -------------------------------------------------------------------
# Load application styling
# -------------------------------------------------------------------

style_path = PROJECT_ROOT / "app" / "components" / "style.css"

if not style_path.is_file():
    raise FileNotFoundError(
        f"Application stylesheet not found: {style_path}"
    )

with style_path.open("r", encoding="utf-8") as css_file:

    st.markdown(
        f"<style>{css_file.read()}</style>",
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------
# Header and introduction
# -------------------------------------------------------------------

header_left, header_right = st.columns(
    [3, 1],
    vertical_alignment="center",
)

with header_left:

    st.markdown(
        """
        <div class="loomiq-brand">
            <div class="loomiq-mark">
                <span></span><span></span><span></span>
            </div>
            <div>
                <div class="loomiq-name">LOOMIQ</div>
                <div class="loomiq-tagline">
                    EVIDENCE-DRIVEN MACHINE INTELLIGENCE
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with header_right:

    st.markdown(
        '<div class="system-status">'
        '<span class="status-dot"></span> KNOWLEDGE BASE CONNECTED'
        '</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="header-rule"></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="eyebrow">RING-SPINNING EQUIPMENT</div>',
    unsafe_allow_html=True,
)

st.title("Equipment diagnostics")

st.markdown(
    """
    <p class="page-intro">
        Investigate machine conditions using your observations and relevant
        technical evidence. Upload a photograph, describe the symptoms, and
        retrieve supporting references for your inspection.
    </p>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Workflow progress
# -------------------------------------------------------------------

result = st.session_state.diagnostic_result

if result:

    stages = [
        ("See", True),
        ("Ask", result["stage"] not in {"analyzing"}),
        ("Retrieve", result["stage"] in {"report", "verified"}),
        ("Reason", result["stage"] in {"report", "verified"}),
        ("Explain", result["stage"] in {"report", "verified"}),
        ("Verify", result["stage"] == "verified"),
    ]

    progress_columns = st.columns(6)

    for column, (label, completed) in zip(progress_columns, stages):

        with column:

            if completed:
                st.markdown(
                    f'<div class="eyebrow">✓ {label.upper()}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="eyebrow">{label.upper()}</div>',
                    unsafe_allow_html=True,
                )


# -------------------------------------------------------------------
# Inspection workspace
# -------------------------------------------------------------------

image_column, symptoms_column = st.columns(
    [1, 1],
    gap="large",
)

with image_column:

    with st.container(border=True):

        st.markdown(
            """
            <div class="section-heading">
                <span class="section-index">01</span>
                <div>
                    <div class="section-title">Machine image</div>
                    <div class="section-description">
                        Add a clear photograph of the affected equipment
                        or component.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_image = st.file_uploader(
            "Upload photograph",
            type=["png", "jpg", "jpeg", "webp"],
            help="Supported formats: PNG, JPG, JPEG and WEBP.",
            label_visibility="collapsed",
            key="machine_image",
        )

        if uploaded_image is not None:

            st.image(
                uploaded_image.getvalue(),
                caption=uploaded_image.name,
                use_container_width=True,
            )

            st.markdown(
                '<div class="upload-note">'
                'Image added to this inspection.'
                '</div>',
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
                <div class="upload-placeholder">
                    <div class="upload-symbol">＋</div>
                    <div class="upload-title">
                        Add equipment photograph
                    </div>
                    <div class="upload-description">
                        PNG, JPG or WEBP
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


with symptoms_column:

    with st.container(border=True):

        st.markdown(
            """
            <div class="section-heading">
                <span class="section-index">02</span>
                <div>
                    <div class="section-title">Observed symptoms</div>
                    <div class="section-description">
                        Describe what you have noticed during machine operation.
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        symptoms = st.text_area(
            "Observed symptoms",
            placeholder=(
                "Describe the symptoms observed during "
                "machine operation..."
            ),
            height=110,
            key="symptoms_input",
        )

        st.markdown(
            """
            <div class="input-guidance">
                <strong>Helpful detail</strong>
                <span>
                    Include the affected component, when the issue occurs,
                    and any change you have observed.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# -------------------------------------------------------------------
# Generate assessment / start new inspection
# -------------------------------------------------------------------

st.markdown(
    '<div class="workspace-actions"></div>',
    unsafe_allow_html=True,
)

action_left, action_right = st.columns(
    [1, 5],
    vertical_alignment="center",
)

with action_left:

    generate = st.button(
        "Generate assessment  →",
        type="primary",
        use_container_width=True,
    )
    
if generate:

    if uploaded_image is None:

        st.error("Upload a machine photograph before continuing.")

    elif not symptoms.strip():

        st.warning("Describe at least one observed symptom.")

    else:

        for question_number in range(1, 4):
            st.session_state.pop(
                f"technician_answer_{question_number}",
                None,
            )

        st.session_state.diagnostic_result = None
        st.session_state.conversation_history = []
        st.session_state.current_question = None

        try:

            result_data = {
                "filename": uploaded_image.name,
                "image": uploaded_image.getvalue(),
                "image_type": uploaded_image.type,
                "symptoms": symptoms.strip(),
                "visual_analysis": None,
                "image_status": None,
                "diagnostic_decision": None,
                "conversation_history": [],
                "evidence": [],
                "report": None,
                "verification": None,
                "stage": "analyzing",
            }

            with st.spinner("Validating photograph..."):

                visual_analysis = analyze_machine_image(
                    result_data["image"],
                    result_data["image_type"],
                )

            result_data["visual_analysis"] = visual_analysis
            result_data["image_status"] = visual_analysis["image_status"]

            if visual_analysis["image_status"] == "relevant":

                with st.spinner("Evaluating diagnostic information..."):

                    decision = generate_next_question(
                        client=azure_client,
                        model=AZURE_MODEL,
                        symptoms=result_data["symptoms"],
                        visual_analysis=visual_analysis,
                        conversation_history=[],
                        max_questions=3,
                    )

                result_data["diagnostic_decision"] = decision

                if decision["status"] == "continue":

                    result_data["stage"] = "asking"

                    st.session_state.current_question = (
                        decision["next_question"]
                    )

                elif decision["status"] == "ready_for_retrieval":

                    with st.spinner(
                        "Retrieving evidence and generating diagnostic report..."
                    ):

                        result_data["conversation_history"] = []

                        result_data = complete_diagnostic_analysis(
                            result_data
                        )

                elif decision["status"] == "escalate":

                    result_data["stage"] = "escalate"

            else:

                result_data["stage"] = "image_review"

            st.session_state.diagnostic_result = result_data
            st.rerun()

        except Exception as exc:

            st.session_state.diagnostic_result = None
            st.session_state.current_question = None

            st.error(f"Diagnostic processing failed: {exc}")


# -------------------------------------------------------------------
# Stage 2: Sequential diagnostic questioning
# -------------------------------------------------------------------

result = st.session_state.diagnostic_result

if result and result["stage"] == "asking":

    current_question = st.session_state.current_question
    decision = result["diagnostic_decision"]

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">DIAGNOSTIC INFORMATION</div>',
        unsafe_allow_html=True,
    )

    st.header("Additional information required")

    st.write(
        "Loomiq is gathering additional information to improve "
        "the relevance of its technical evidence retrieval."
    )

    questions_asked = len(
        st.session_state.conversation_history
    )

    st.caption(f"Question {questions_asked + 1} of 3")

    if decision["information_gaps"]:

        with st.expander("Why is more information needed?"):

            for gap in decision["information_gaps"]:
                st.write(f"- {gap}")

    if current_question:

        with st.form("sequential_follow_up_form"):

            st.markdown(
                f"**{current_question['question']}**"
            )

            st.caption(
                f"Why this matters: {current_question['reason']}"
            )

            technician_answer = st.text_area(
                "Technician response",
                placeholder=(
                    "Describe what you observed or provide "
                    "an existing measurement..."
                ),
                height=110,
                key=f"technician_answer_{questions_asked + 1}",
            )

            submitted = st.form_submit_button(
                "Submit answer",
                type="primary",
                use_container_width=True,
            )

        if submitted:

            if not technician_answer.strip():

                st.warning("Please provide an answer before continuing.")

            else:

                new_history = (
                    st.session_state.conversation_history.copy()
                )

                new_history.append({
                    "question": current_question["question"],
                    "answer": technician_answer.strip(),
                })

                try:

                    with st.spinner("Evaluating your response..."):

                        decision = generate_next_question(
                            client=azure_client,
                            model=AZURE_MODEL,
                            symptoms=result["symptoms"],
                            visual_analysis=result["visual_analysis"],
                            conversation_history=new_history,
                            max_questions=3,
                        )

                    result["conversation_history"] = new_history
                    result["diagnostic_decision"] = decision

                    st.session_state.conversation_history = new_history

                    if decision["status"] == "continue":

                        st.session_state.current_question = (
                            decision["next_question"]
                        )

                        result["stage"] = "asking"

                    elif decision["status"] == "ready_for_retrieval":

                        st.session_state.current_question = None

                        with st.spinner(
                            "Retrieving evidence and generating diagnostic report..."
                        ):

                            result = complete_diagnostic_analysis(result)

                    elif decision["status"] == "escalate":

                        result["stage"] = "escalate"
                        st.session_state.current_question = None

                    st.session_state.diagnostic_result = result
                    st.rerun()

                except Exception as exc:

                    st.error(
                        f"Could not process the response: {exc}"
                    )


# -------------------------------------------------------------------
# Stage 3: Escalation
# -------------------------------------------------------------------

result = st.session_state.diagnostic_result

if result and result["stage"] == "escalate":

    decision = result["diagnostic_decision"]

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )

    st.warning(
        "Human investigation is required before proceeding."
    )

    st.write(decision["reason"])

    if decision["information_gaps"]:

        st.markdown("**Unresolved information gaps**")

        for gap in decision["information_gaps"]:
            st.write(f"- {gap}")

    st.info(
        "The system has stopped automated questioning. "
        "No definitive fault diagnosis has been generated."
    )


# -------------------------------------------------------------------
# Image review for unsuitable photographs
# -------------------------------------------------------------------

result = st.session_state.diagnostic_result

if result and result["stage"] == "image_review":

    status = result["image_status"]

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )

    st.header("Photograph review")

    if status == "unrelated":

        st.error(
            "The photograph does not appear to show relevant "
            "ring-spinning machinery."
        )

    elif status == "unclear":

        st.warning(
            "The equipment type could not be identified confidently."
        )

    elif status == "insufficient":

        st.warning(
            "The photograph does not provide enough visual detail."
        )

    visual = result["visual_analysis"]

    st.write(visual["reason"])

    st.caption(
        f"AI-reported image confidence: {visual['confidence']:.0%}"
    )

    if visual["limitations"]:

        st.markdown("**Image limitations**")

        for limitation in visual["limitations"]:
            st.write(f"- {limitation}")

    st.info(
        "Upload a clearer photograph of a ring-spinning frame "
        "or a relevant component to continue."
    )


# -------------------------------------------------------------------
# Stage 5: Evidence-backed diagnostic report
# -------------------------------------------------------------------

result = st.session_state.diagnostic_result

if result and result["stage"] in {"report", "verified"}:

    visual = result["visual_analysis"]
    report = result["report"]

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">INSPECTION OUTPUT</div>',
        unsafe_allow_html=True,
    )

    st.header("Diagnostic report")

    st.markdown(
        """
        <p class="report-intro">
            This report evaluates the submitted photograph, technician
            observations and retrieved technical references. Possible
            causes are evidence-based investigation directions, not
            confirmed mechanical faults.
        </p>
        """,
        unsafe_allow_html=True,
    )

    report_image, report_details = st.columns(
        [0.9, 1.5],
        gap="large",
    )

    with report_image:

        with st.container(border=True):

            st.markdown("**Submitted photograph**")

            st.image(
                result["image"],
                caption=result["filename"],
                use_container_width=True,
            )

            st.caption(
                "Visual observations do not independently establish a fault."
            )

    with report_details:

        with st.container(border=True):

            st.markdown("**Reported symptoms**")
            st.write(result["symptoms"])

            st.markdown("**Visual description**")
            st.write(visual["image_description"])

            st.markdown("**Detected components**")

            if visual["detected_components"]:

                for component in visual["detected_components"]:
                    st.write(f"- {component}")

            else:
                st.write("No identifiable components were recorded.")

            st.markdown("**Visible conditions**")

            if visual["visible_conditions"]:

                for condition in visual["visible_conditions"]:
                    st.write(f"- {condition}")

            else:
                st.write("No specific visible conditions were recorded.")

            st.markdown("**Possible visual abnormalities**")

            if visual["possible_visual_abnormalities"]:

                for abnormality in visual["possible_visual_abnormalities"]:
                    st.write(f"- {abnormality}")

            else:
                st.write("No clear visible abnormalities were identified.")

            st.caption(
                f"AI-reported image confidence: {visual['confidence']:.0%}"
            )

            if visual["limitations"]:

                st.markdown("**Visual limitations**")

                for limitation in visual["limitations"]:
                    st.write(f"- {limitation}")


    # ---------------------------------------------------------------
    # Reasoning summary
    # ---------------------------------------------------------------

    st.markdown("### Diagnostic reasoning")

    st.markdown("**Inspection summary**")
    st.write(report["inspection_summary"])

    st.markdown("**Overall assessment**")
    st.write(report["overall_assessment"])

    if report["possible_causes"]:

        st.markdown("### Possible causes")

        for index, cause in enumerate(
            report["possible_causes"],
            start=1,
        ):

            with st.container(border=True):

                st.markdown(
                    f"**{index}. {cause['cause']}**"
                )

                st.caption(
                    f"Assessment: {cause['assessment'].replace('_', ' ').title()}"
                )

                st.write(cause["reasoning"])

                if cause["supporting_evidence"]:

                    st.markdown("**Supporting technical evidence**")

                    for chunk_id in cause["supporting_evidence"]:

                        matching = next(
                            (
                                item for item in result["evidence"]
                                if str(item["chunk_id"]) == chunk_id
                            ),
                            None,
                        )

                        if matching:

                            st.write(
                                f"- {matching.get('source_file', 'Unknown')} "
                                f"— Page {matching.get('pdf_page', 'N/A')} "
                                f"(Chunk {chunk_id})"
                            )

                if cause["contradictory_evidence"]:

                    st.markdown("**Contradictory evidence**")

                    for chunk_id in cause["contradictory_evidence"]:

                        matching = next(
                            (
                                item for item in result["evidence"]
                                if str(item["chunk_id"]) == chunk_id
                            ),
                            None,
                        )

                        if matching:

                            st.write(
                                f"- {matching.get('source_file', 'Unknown')} "
                                f"— Page {matching.get('pdf_page', 'N/A')} "
                                f"(Chunk {chunk_id})"
                            )

                if cause["missing_information"]:

                    st.markdown("**Missing information**")

                    for item in cause["missing_information"]:
                        st.write(f"- {item}")

                st.markdown("**Recommended inspection**")
                st.write(cause["recommended_inspection"])

    else:

        st.info(
            "No possible cause could be established from the available "
            "technical evidence. Further investigation is required."
        )


    # ---------------------------------------------------------------
    # Unresolved information and recommended actions
    # ---------------------------------------------------------------

    if report["information_gaps"]:

        st.markdown("### Information gaps")

        for gap in report["information_gaps"]:
            st.write(f"- {gap}")

    st.markdown("### Recommended next steps")

    for step in report["recommended_next_steps"]:
        st.write(f"- {step}")

    if report["limitations"]:

        with st.expander("Assessment limitations"):

            for limitation in report["limitations"]:
                st.write(f"- {limitation}")


    # ---------------------------------------------------------------
    # Retrieved technical evidence
    # ---------------------------------------------------------------

    st.markdown("### Retrieved technical references")

    if result["evidence"]:

        for index, item in enumerate(result["evidence"], start=1):

            source = item.get("source_file", "Unknown")
            page = item.get("pdf_page", "Not specified")
            similarity = item.get("similarity")
            chunk_id = item["chunk_id"]

            with st.expander(
                f"Reference {index} | {source} | Page {page}",
                expanded=(index == 1),
            ):

                if similarity is not None:

                    st.caption(
                        f"Semantic similarity: {float(similarity):.3f}"
                    )

                st.write(item["text"])

                st.caption(
                    f"Chunk ID: {chunk_id} | Source: {source} | Page: {page}"
                )

    else:

        st.warning(
            "No relevant technical passages were retrieved."
        )


    # ---------------------------------------------------------------
    # Stage 6: Technician verification
    # ---------------------------------------------------------------

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="eyebrow">HUMAN OVERSIGHT</div>',
        unsafe_allow_html=True,
    )

    st.header("Technician verification")

    st.write(
        "Review the report and record whether its findings are "
        "consistent with your inspection. Your response is recorded "
        "as a human verification decision; it does not independently "
        "prove a mechanical fault."
    )

    if result["stage"] == "report":

        with st.form("technician_verification_form"):

            verification_status = st.radio(
                "Your assessment of this report",
                options=[
                    "Confirmed",
                    "Not confirmed",
                    "Inconclusive",
                ],
                index=2,
            )

            verification_comments = st.text_area(
                "Technician comments",
                placeholder=(
                    "Add inspection findings, corrections, "
                    "or additional observations..."
                ),
                height=110,
            )

            verify_submitted = st.form_submit_button(
                "Submit verification",
                type="primary",
                use_container_width=True,
            )

        if verify_submitted:

            result["verification"] = {
                "status": verification_status,
                "comments": verification_comments.strip(),
            }

            result["stage"] = "verified"

            st.session_state.diagnostic_result = result
            st.rerun()

    else:

        verification = result["verification"]

        st.success("Technician verification recorded.")

        st.markdown(
            f"**Verification status:** {verification['status']}"
        )

        if verification["comments"]:

            st.markdown("**Technician comments**")
            st.write(verification["comments"])

        st.caption(
            "This verification is currently held in the Streamlit session. "
            "It is not yet saved to permanent database storage."
        )


# -------------------------------------------------------------------
# Footer
# -------------------------------------------------------------------

st.markdown(
    """
    <div class="loomiq-footer">
        <span>LOOMIQ</span>
        <span>Evidence first. Diagnosis with context.</span>
    </div>
    """,
    unsafe_allow_html=True,
)
