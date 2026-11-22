import sys
import os
import re
import base64
import html
import json
import uuid
from datetime import datetime
from pathlib import Path
from io import BytesIO

import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image


# -------------------------------------------------------------------
# Project configuration
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

load_dotenv(PROJECT_ROOT / ".env")

from src.retrieve_chunks import retrieve_chunks
from src.evidence_validation import validate_retrieved_evidence
from src.query_normalization import normalize_query
from src.diagnostic_agent import generate_next_question

# Completed inspections are saved here so they survive page refreshes.
HISTORY_DIR = PROJECT_ROOT / "data" / "history"


# -------------------------------------------------------------------
# Azure AI Foundry configuration
# -------------------------------------------------------------------

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_MODEL = os.getenv("AZURE_OPENAI_MODEL_NAME", "").strip()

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

IMAGE_ANALYSIS_PROMPT = """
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

# -------------------------------------------------------------------
# Image input validation
# -------------------------------------------------------------------

MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_WIDTH = 12_000
MAX_IMAGE_HEIGHT = 12_000
MAX_IMAGE_PIXELS = 20_000_000

SUPPORTED_IMAGE_FORMATS = {
    "JPEG": "image/jpeg",
    "PNG": "image/png",
    "WEBP": "image/webp",
}


def validate_image_upload(image_bytes):
    """
    Validate uploaded image bytes and return the actual MIME type.

    The image format is determined from its contents rather than
    trusting the filename or browser-provided MIME type.
    """

    if not isinstance(image_bytes, bytes) or not image_bytes:
        raise ValueError("The uploaded image is empty or invalid.")

    if len(image_bytes) > MAX_IMAGE_SIZE_BYTES:
        raise ValueError("The image must not exceed 10 MB.")

    try:
        with Image.open(BytesIO(image_bytes)) as image:

            actual_format = image.format

            if actual_format not in SUPPORTED_IMAGE_FORMATS:
                raise ValueError(
                    "Unsupported image format. "
                    "Upload a JPEG, PNG or WEBP image."
                )

            width, height = image.size

            if width <= 0 or height <= 0:
                raise ValueError("The image dimensions are invalid.")

            if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                raise ValueError(
                    "Image dimensions must not exceed "
                    "12,000 Ã— 12,000 pixels."
                )

            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    "The image contains too many pixels. "
                    "Maximum allowed: 20 million pixels."
                )

            image.verify()

    except ValueError:
        raise

    except Exception as exc:
        raise ValueError(
            "The uploaded file is not a valid or readable image."
        ) from exc

    return SUPPORTED_IMAGE_FORMATS[actual_format]


def analyze_machine_image(image_bytes, image_type):

    encoded_image = base64.b64encode(image_bytes).decode("utf-8")

    response = azure_client.chat.completions.create(
        model=AZURE_MODEL,
        messages=[
            {"role": "system", "content": IMAGE_ANALYSIS_PROMPT},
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

    allowed_statuses = {"relevant", "unrelated", "unclear", "insufficient"}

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

    for field in [
        "detected_components",
        "visible_conditions",
        "possible_visual_abnormalities",
        "limitations",
    ]:
        result[field] = require_string_list(result[field], field)

    result["confidence"] = float(confidence)

    return result


# -------------------------------------------------------------------
# Stage 2: Adaptive diagnostic questioning (query building)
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
        top_k=3,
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

        item["chunk_id"] = require_string(
             item["chunk_id"],
             "Retrieved evidence chunk ID",
         )

        require_string(item["text"], "Retrieved evidence text")

    return evidence


# -------------------------------------------------------------------
# Stage 4 and 5: Diagnostic reasoning and report generation
# -------------------------------------------------------------------

REPORT_PROMPT = """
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
- Technician responses and visual observations are inspection inputs,
  NOT technical evidence references.
- Never use a technician response, observation, symptom, question,
  or any other descriptive sentence as a chunk ID.
- Every supporting_evidence and contradictory_evidence entry
  MUST be an exact chunk_id from the supplied retrieved passages.
- If a technician observation supports an assessment, explain it
  in the reasoning field. Do not put it in an evidence reference.
- If no retrieved passage supports or contradicts a cause,
  return an empty list for the corresponding evidence references.
- Do not invent technical references, source names, page numbers
  or chunk IDs.
- Do not treat semantic similarity as diagnostic probability.
- Do not interpret AI image confidence as fault probability.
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

ALLOWED_ASSESSMENTS = {
    "supported",
    "possible",
    "weakly_supported",
    "insufficient_evidence",
}

REQUIRED_CAUSE_FIELDS = {
    "cause",
    "assessment",
    "reasoning",
    "supporting_evidence",
    "contradictory_evidence",
    "missing_information",
    "recommended_inspection",
}


def build_no_evidence_report():
    """Report used when retrieval returns nothing: no invented causes."""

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
            "Visual observations do not independently establish "
            "a mechanical fault.",
        ],
    }


def validate_evidence_references(cause, field, available_chunk_ids):
    """Ensure an evidence list only contains retrieved chunk IDs."""

    references = cause[field]

    if not isinstance(references, list):
        raise ValueError(f"{field} must be a list.")

    if not all(
        isinstance(reference, (str, int)) and not isinstance(reference, bool)
        for reference in references
    ):
        raise ValueError(f"{field} contains an invalid reference.")

    references = [str(reference) for reference in references]

    unknown_references = set(references) - available_chunk_ids

    if unknown_references:
        raise ValueError(
            "The report referenced evidence that was not retrieved: "
            f"{sorted(unknown_references)}"
        )

    return references


def validate_possible_cause(cause, available_chunk_ids):

    if not isinstance(cause, dict):
        raise ValueError("Invalid possible-cause record.")

    if REQUIRED_CAUSE_FIELDS - cause.keys():
        raise ValueError("A possible cause is missing required fields.")

    cause["cause"] = require_string(cause["cause"], "Possible cause")

    cause["assessment"] = require_string(
        cause["assessment"],
        "Cause assessment",
    )

    if cause["assessment"] not in ALLOWED_ASSESSMENTS:
        raise ValueError("Invalid possible-cause assessment.")

    cause["reasoning"] = require_string(
        cause["reasoning"],
        "Cause reasoning",
    )

    cause["recommended_inspection"] = require_string(
        cause["recommended_inspection"],
        "Recommended inspection",
    )

    for field in ["supporting_evidence", "contradictory_evidence"]:
        cause[field] = validate_evidence_references(
            cause,
            field,
            available_chunk_ids,
        )

    cause["missing_information"] = require_string_list(
        cause["missing_information"],
        "Cause missing information",
    )

    if cause["assessment"] == "supported" and not cause["supporting_evidence"]:
        raise ValueError(
            "A supported cause must include at least one "
            "supporting evidence reference."
        )

    return cause


def generate_diagnostic_report(result, evidence):

    # Without technical evidence, do not invent possible causes.
    if not evidence:
        return build_no_evidence_report()

    evidence_context = [
        {
            "chunk_id": str(item["chunk_id"]),
            "source_file": item.get("source_file", "Unknown"),
            "pdf_page": item.get("pdf_page"),
            "text": item["text"],
        }
        for item in evidence
    ]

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
        "technician_responses": result["conversation_history"],
        "retrieved_technical_evidence": evidence_context,
    }

    response = azure_client.chat.completions.create(
        model=AZURE_MODEL,
        messages=[
            {"role": "system", "content": REPORT_PROMPT},
            {"role": "user", "content": json.dumps(context)},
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

    available_chunk_ids = {str(item["chunk_id"]) for item in evidence}

    report["possible_causes"] = [
        validate_possible_cause(cause, available_chunk_ids)
        for cause in report["possible_causes"]
    ]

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
# Diagnostic history storage (one JSON file + one image per inspection)
# -------------------------------------------------------------------

PERSISTED_STAGES = {"report", "verified", "escalate"}


def save_history_record(result):
    """Save an inspection using temporary files and atomic replacement."""

    temporary_paths = []

    try:
        HISTORY_DIR.mkdir(parents=True, exist_ok=True)

        record_id = result["id"]

        if not is_valid_record_id(record_id):
            raise ValueError("Invalid inspection record ID.")

        data = {
            key: value
            for key, value in result.items()
            if key not in {"image", "saved_stage"}
        }

        # Write the JSON record to a temporary file.
        temporary_json_path = (
            HISTORY_DIR / f".{record_id}.{uuid.uuid4().hex}.json.tmp"
        )
        temporary_paths.append(temporary_json_path)

        temporary_json_path.write_text(
            json.dumps(data, indent=2, default=str),
            encoding="utf-8",
        )

        # Prepare the image before replacing existing files.
        if result.get("image"):
            temporary_image_path = (
                HISTORY_DIR / f".{record_id}.{uuid.uuid4().hex}.img.tmp"
            )
            temporary_paths.append(temporary_image_path)

            temporary_image_path.write_bytes(result["image"])

            os.replace(
                temporary_image_path,
                HISTORY_DIR / f"{record_id}.img",
            )

        # Replace JSON last.
        os.replace(
            temporary_json_path,
            HISTORY_DIR / f"{record_id}.json",
        )

        result["saved_stage"] = result["stage"]

    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.warning(f"Could not save this inspection to history: {exc}")

    finally:
        # Clean up temporary files after success or failure.
        for temporary_path in temporary_paths:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                pass


def persist_if_needed(result):
    """Save the inspection when it reaches a persisted workflow stage."""

    if not isinstance(result, dict):
        return

    stage = result.get("stage")

    if (
        result.get("id")
        and isinstance(stage, str)
        and stage in PERSISTED_STAGES
        and result.get("saved_stage") != stage
    ):
        save_history_record(result)


def is_valid_record_id(record_id):
    """Check that a history ID matches the application's ID format."""

    return (
        isinstance(record_id, str)
        and re.fullmatch(
            r"\d{8}-\d{6}-[0-9a-f]{6}",
            record_id,
        ) is not None
    )


def is_valid_history_record(record, expected_id=None):
    """Validate the essential structure of a saved diagnostic record."""

    if not isinstance(record, dict):
        return False

    record_id = record.get("id")

    if not is_valid_record_id(record_id):
        return False

    if expected_id is not None and record_id != expected_id:
        return False

    required_strings = (
        "created_at",
        "filename",
        "image_type",
        "symptoms",
        "image_status",
    )

    for field in required_strings:
        if not isinstance(record.get(field), str):
            return False

    if not isinstance(record.get("visual_analysis"), dict):
        return False

    if not isinstance(record.get("diagnostic_decision"), dict):
        return False

    if not isinstance(record.get("conversation_history"), list):
        return False

    if not isinstance(record.get("evidence"), list):
        return False

    stage = record.get("stage")

    if not isinstance(stage, str) or stage not in PERSISTED_STAGES:
        return False

    if stage in {"report", "verified"}:
        if not isinstance(record.get("report"), dict):
            return False

    if stage == "verified":
        if not isinstance(record.get("verification"), dict):
            return False

    return True


def load_history():
    """Return valid saved inspections, newest first (without image bytes)."""

    records = []

    if not HISTORY_DIR.is_dir():
        return records

    for path in HISTORY_DIR.glob("*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            continue

        if not is_valid_history_record(record, expected_id=path.stem):
            continue

        records.append(record)

    records.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )

    return records


def load_record(record_id):
    """Load one validated history record and its optional image."""

    if not is_valid_record_id(record_id):
        return None

    path = HISTORY_DIR / f"{record_id}.json"

    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not is_valid_history_record(record, expected_id=record_id):
        return None

    image_path = HISTORY_DIR / f"{record_id}.img"

    try:
        record["image"] = (
            image_path.read_bytes() if image_path.is_file() else None
        )
    except OSError:
        record["image"] = None

    return record


def record_status_label(record):
    """Return the human-readable history status and verification state."""

    stage = record.get("stage")

    if stage == "verified":
        verification = record.get("verification") or {}
        return f"Verified Â· {verification.get('status', 'Recorded')}", True

    if stage == "report":
        return "Report generated", False

    if stage == "escalate":
        return "Escalated for human review", False

    return "Incomplete", False
def shorten(text, limit):
    """Shorten text to the specified character limit."""

    text = " ".join(str(text).split())

    return text if len(text) <= limit else text[: limit - 1].rstrip() + "â€¦"

# -------------------------------------------------------------------
# Streamlit configuration and application branding
# -------------------------------------------------------------------

APP_LOGO_PATH = PROJECT_ROOT / "assets" / "logo.jfif"

if not APP_LOGO_PATH.is_file():
    raise FileNotFoundError(
        f"LOOMIQ logo not found: {APP_LOGO_PATH}"
    )

APP_ICON = Image.open(APP_LOGO_PATH).convert("RGB")
LOGO_B64 = base64.b64encode(APP_LOGO_PATH.read_bytes()).decode("utf-8")

st.set_page_config(
    page_title="LOOMIQ | Equipment Diagnostics",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)


# -------------------------------------------------------------------
# Session state
# -------------------------------------------------------------------

DEFAULT_STATE = {
    "diagnostic_result": None,
    "conversation_history": [],
    "current_question": None,
    "page": "current",
    "selected_record": None,
    "knowledge_query": "",
    "knowledge_results": None,
    "knowledge_validation": None,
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
# Navigation callbacks
# -------------------------------------------------------------------

def go_to(page):
    st.session_state.page = page


def open_record(record_id):
    st.session_state.selected_record = record_id
    st.session_state.page = "record"


def start_new_diagnosis():
    """Reset the inspection workspace and return to it."""

    for key in ["machine_image", "symptoms_input"]:
        st.session_state.pop(key, None)

    for question_number in range(1, 4):
        st.session_state.pop(f"technician_answer_{question_number}", None)

    st.session_state.diagnostic_result = None
    st.session_state.conversation_history = []
    st.session_state.current_question = None
    st.session_state.page = "current"


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------

NAV_ITEMS = [
    ("current", "", "Current diagnosis"),
    ("history", "", "Diagnostic history"),
    ("knowledge", "", "Technical knowledge"),
]

history_records = load_history()

# The record view belongs to the history section.
active_nav = (
    "history" if st.session_state.page == "record"
    else st.session_state.page
)

# Highlight the active navigation item.
st.markdown(
    f"<style>[data-testid='stSidebar'] .st-key-nav_{active_nav} "
    "div.stButton > button {"
    "background: rgba(255,255,255,0.10) !important;"
    "color: #FFFFFF !important;}</style>",
    unsafe_allow_html=True,
)

with st.sidebar:

    st.markdown(
        f"""
        <div class="sb-brand-container">
            <div class="sb-brand-row">
                <img
                    src="data:image/jpeg;base64,{LOGO_B64}"
                    class="sb-logo"
                />
                <div class="sb-brand">LOOMIQ</div>
            </div>
            <div class="sb-tagline">INDUSTRIAL INTELLIGENCE</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.button(
        "New diagnosis",
        type="primary",
        use_container_width=True,
        on_click=start_new_diagnosis,
        key="new_diagnosis",
    )

    st.markdown(
        '<div class="sb-label">Workspace</div>',
        unsafe_allow_html=True,
    )

    for page_key, glyph, label in NAV_ITEMS:

        st.button(
            f"{glyph}   {label}".strip(),
            key=f"nav_{page_key}",
            use_container_width=True,
            on_click=go_to,
            args=(page_key,),
        )

    st.markdown(
        '<div class="sb-divider"></div>'
        '<div class="sb-label" style="margin-top:0">'
        'Recent investigations</div>',
        unsafe_allow_html=True,
    )

    if history_records:

        for record in history_records[:3]:

            st.button(
                shorten(record.get("symptoms", "Inspection"), 30),
                key=f"recent_{record['id']}",
                use_container_width=True,
                on_click=open_record,
                args=(record["id"],),
            )

    else:

        st.markdown(
            '<div class="sb-empty">No investigations yet</div>',
            unsafe_allow_html=True,
        )
# -------------------------------------------------------------------
# Shared page components
# -------------------------------------------------------------------

def render_page_header(eyebrow, title, intro):

    header_left, header_right = st.columns(
        [3, 1],
        vertical_alignment="center",
    )

    with header_left:
        st.markdown(
            f'<div class="workspace-eyebrow">{eyebrow}</div>',
            unsafe_allow_html=True,
        )

    with header_right:
        st.markdown(
            '<div class="status-pill"></div>',
            unsafe_allow_html=True,
        )

    st.title(title)

    st.markdown(
        f'<p class="page-intro">{intro}</p>',
        unsafe_allow_html=True,
    )


def render_separator():

    st.markdown(
        '<div class="report-separator"></div>',
        unsafe_allow_html=True,
    )


def render_eyebrow(text):

    st.markdown(
        f'<div class="eyebrow">{text}</div>',
        unsafe_allow_html=True,
    )


def render_section_heading(index, title, description):

    st.markdown(
        f"""
        <div class="section-heading">
            <span class="section-index">{index}</span>
            <div>
                <div class="section-title">{title}</div>
                <div class="section-description">{description}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_bullets(title, items, empty_text=None):
    """Bold title followed by a bullet list (or an empty-state line)."""

    if not items and empty_text is None:
        return

    st.markdown(f"**{title}**")

    if items:
        for entry in items:
            st.write(f"- {entry}")
    else:
        st.write(empty_text)


def render_stage_row(result):

    stage = result["stage"] if result else None

    finished = stage in {"report", "verified"}

    ask_done = (
        stage in {"report", "verified"}
        or (
            stage == "escalate"
            and bool(result.get("conversation_history"))
        )
    )

    steps = [
        ("01", "SEE", result is not None and stage != "analyzing"),
        ("02", "ASK", ask_done),
        ("03", "RETRIEVE", finished),
        ("04", "REASON", finished),
        ("05", "EXPLAIN", finished),
        ("06", "VERIFY", stage == "verified"),
    ]

    items = "".join(
        f'<div class="stage{" done" if done else ""}">'
        f'<span class="stage-num">{"âœ“" if done else number}</span>{label}'
        f'</div>'
        for number, label, done in steps
    )

    st.markdown(
        f'<div class="stage-row">{items}</div>',
        unsafe_allow_html=True,
    )


def render_footer():

    st.markdown(
        """
        <div class="loomiq-footer">
            <span>LOOMIQ</span>
            <span>Evidence first. Diagnosis with context.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_evidence_reference(index, item, expanded=False):

    source = item.get("source_file", "Unknown")
    page = item.get("pdf_page", "Not specified")
    similarity = item.get("similarity")
    chunk_id = item["chunk_id"]

    with st.expander(
        f"Reference {index} | {source} | Page {page}",
        expanded=expanded,
    ):

        if similarity is not None:

            try:
                st.caption(
                    f"Semantic similarity: {float(similarity):.3f}"
                )
            except (TypeError, ValueError):
                pass

        st.write(item["text"])

        st.caption(
            f"Chunk ID: {chunk_id} | Source: {source} | Page: {page}"
        )


def render_evidence_list(title, chunk_ids, evidence):
    """List the source and page behind each referenced chunk ID."""

    if not chunk_ids:
        return

    st.markdown(f"**{title}**")

    for chunk_id in chunk_ids:

        matching = next(
            (
                item for item in evidence
                if str(item["chunk_id"]) == chunk_id
            ),
            None,
        )

        if matching:
            st.write(
                f"- {matching.get('source_file', 'Unknown')} "
                f"â€” Page {matching.get('pdf_page', 'N/A')} "
                f"(Chunk {chunk_id})"
            )


# -------------------------------------------------------------------
# Result sections (shared by the live workflow and history records)
# -------------------------------------------------------------------

def render_escalation(result):

    decision = result["diagnostic_decision"]

    render_separator()

    st.warning("Human investigation is required before proceeding.")

    st.write(decision["reason"])

    if decision["information_gaps"]:
        render_bullets(
            "Unresolved information gaps",
            decision["information_gaps"],
        )

    st.info(
        "The system has stopped automated questioning. "
        "No definitive fault diagnosis has been generated."
    )


def render_image_review(result):

    status = result["image_status"]

    render_separator()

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

    render_bullets("Image limitations", visual["limitations"])

    st.info(
        "Upload a clearer photograph of a ring-spinning frame "
        "or a relevant component to continue."
    )


def render_possible_cause(index, cause, evidence):

    with st.container(border=True):

        st.markdown(f"**{index}. {cause['cause']}**")

        st.caption(
            f"Assessment: {cause['assessment'].replace('_', ' ').title()}"
        )

        st.write(cause["reasoning"])

        render_evidence_list(
            "Supporting technical evidence",
            cause["supporting_evidence"],
            evidence,
        )

        render_evidence_list(
            "Contradictory evidence",
            cause["contradictory_evidence"],
            evidence,
        )

        render_bullets("Missing information", cause["missing_information"])

        st.markdown("**Recommended inspection**")
        st.write(cause["recommended_inspection"])


def render_verification(result, interactive):
    """Stage 6: technician verification form or recorded decision."""

    render_separator()

    render_eyebrow("HUMAN OVERSIGHT")

    st.header("Technician verification")

    st.write(
        "Review the report and record whether its findings are "
        "consistent with your inspection. Your response is recorded "
        "as a human verification decision; it does not independently "
        "prove a mechanical fault."
    )

    if result["stage"] == "report" and interactive:

        with st.form("technician_verification_form"):

            verification_status = st.radio(
                "Your assessment of this report",
                options=["Confirmed", "Not confirmed", "Inconclusive"],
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

            persist_if_needed(result)

            st.session_state.diagnostic_result = result
            st.rerun()

    elif result["stage"] == "verified":

        verification = result["verification"]

        if interactive:
            st.success("Technician verification recorded.")

        st.markdown(
            f"**Verification status:** {verification['status']}"
        )

        if verification.get("comments"):
            st.markdown("**Technician comments**")
            st.write(verification["comments"])

        st.caption(
            "Verification is saved with this inspection in the "
            "diagnostic history."
        )

    else:

        st.info(
            "No technician verification was recorded for this inspection."
        )


def render_report(result, interactive):
    """Evidence-backed report. `interactive` enables the verification form."""

    visual = result["visual_analysis"]
    report = result["report"]

    render_separator()

    render_eyebrow("INSPECTION OUTPUT")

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

            if result.get("image"):

                st.image(
                    result["image"],
                    caption=result["filename"],
                    use_container_width=True,
                )

            else:
                st.caption(
                    f"Photograph not available ({result['filename']})."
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

            render_bullets(
                "Detected components",
                visual["detected_components"],
                empty_text="No identifiable components were recorded.",
            )

            render_bullets(
                "Visible conditions",
                visual["visible_conditions"],
                empty_text="No specific visible conditions were recorded.",
            )

            render_bullets(
                "Possible visual abnormalities",
                visual["possible_visual_abnormalities"],
                empty_text="No clear visible abnormalities were identified.",
            )

            st.caption(
                f"AI-reported image confidence: {visual['confidence']:.0%}"
            )

            render_bullets("Visual limitations", visual["limitations"])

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

        for index, cause in enumerate(report["possible_causes"], start=1):
            render_possible_cause(index, cause, result["evidence"])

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
            render_evidence_reference(index, item, expanded=(index == 1))

    else:

        st.warning("No relevant technical passages were retrieved.")

    render_verification(result, interactive)


# -------------------------------------------------------------------
# Page: Current diagnosis (image -> action -> questions -> report)
# -------------------------------------------------------------------

def render_questioning(result):

    current_question = st.session_state.current_question
    decision = result["diagnostic_decision"]

    render_separator()

    render_eyebrow("DIAGNOSTIC INFORMATION")

    st.header("Additional information required")

    st.write(
        "Loomiq is gathering additional information to improve "
        "the relevance of its technical evidence retrieval."
    )

    questions_asked = len(st.session_state.conversation_history)

    st.caption(f"Question {questions_asked + 1} of 3")

    if decision["information_gaps"]:

        with st.expander("Why is more information needed?"):

            for gap in decision["information_gaps"]:
                st.write(f"- {gap}")

    if not current_question:
        return

    with st.form("sequential_follow_up_form"):

        st.markdown(f"**{current_question['question']}**")

        st.caption(f"Why this matters: {current_question['reason']}")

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

    if not submitted:
        return

    if not technician_answer.strip():
        st.warning("Please provide an answer before continuing.")
        return

    new_history = st.session_state.conversation_history.copy()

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

            st.session_state.current_question = decision["next_question"]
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

        persist_if_needed(result)

        st.session_state.diagnostic_result = result
        st.rerun()

    except Exception as exc:

        st.error(f"Could not process the response: {exc}")


def resolve_image_source(uploaded_image, result):
    """Return (bytes, filename, mime_type) for the inspection, or None."""

    if uploaded_image is not None:
        return (
            uploaded_image.getvalue(),
            uploaded_image.name,
            uploaded_image.type or "image/png",
        )

    if result and result.get("image"):
        return (
            result["image"],
            result["filename"],
            result["image_type"],
        )

    return None


def run_new_assessment(image_source, symptoms):
    """Run image analysis and the first diagnostic decision."""

    image_bytes, image_name, image_type = image_source

    st.session_state.diagnostic_result = None
    st.session_state.conversation_history = []
    st.session_state.current_question = None

    try:
        image_type = validate_image_upload(image_bytes)

        created = datetime.now()
        result_data = {
            "id": f"{created:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
            "created_at": created.isoformat(timespec="seconds"),
            "filename": image_name,
            "image": image_bytes,
            "image_type": image_type,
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

        with st.spinner("Analyzing photograph..."):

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
                st.session_state.current_question = decision["next_question"]

            elif decision["status"] == "ready_for_retrieval":

                with st.spinner(
                    "Retrieving evidence and generating diagnostic report..."
                ):
                    result_data = complete_diagnostic_analysis(result_data)

            elif decision["status"] == "escalate":

                result_data["stage"] = "escalate"

        else:

            result_data["stage"] = "image_review"

        persist_if_needed(result_data)

        st.session_state.diagnostic_result = result_data
        st.rerun()

    except Exception as exc:

        st.session_state.diagnostic_result = None
        st.session_state.current_question = None

        st.error(f"Diagnostic processing failed: {exc}")


def render_current_diagnosis():

    result = st.session_state.diagnostic_result

    render_page_header(
        "DIAGNOSTIC WORKSPACE Â· RING-SPINNING EQUIPMENT",
        "Machine investigation.",
        "Upload a clear photograph of the affected equipment and "
        "describe the symptoms you have observed.",
    )

    render_stage_row(result)

    # ---------------------------------------------------------------
    # 01 Machine image
    # ---------------------------------------------------------------

    with st.container(border=True):

        render_section_heading(
            "01",
            "Machine image",
            "Add a clear photograph of the affected equipment "
            "or component.",
        )

        uploaded_image = st.file_uploader(
            "Upload photograph",
            type=["png", "jpg", "jpeg", "webp"],
            max_upload_size=10,
            help="Supported formats: PNG, JPG, JPEG and WEBP.",
            label_visibility="collapsed",
            key="machine_image",
        )

        if uploaded_image is not None:

            image_bytes = uploaded_image.getvalue()

            try:
                validate_image_upload(image_bytes)

                st.image(
                    image_bytes,
                    caption=uploaded_image.name,
                    use_container_width=True,
                )

                st.markdown(
                    '<div class="upload-note">'
                    'Image added to this inspection.'
                    '</div>',
                    unsafe_allow_html=True,
                )

            except ValueError as exc:
                st.error(f"Invalid image: {exc}")

        elif result and result.get("image"):

            st.image(
                result["image"],
                caption=result["filename"],
                use_container_width=True,
            )

            st.markdown(
                '<div class="upload-note">'
                'Image from the current inspection.'
                '</div>',
                unsafe_allow_html=True,
            )

        else:

            st.markdown(
                """
                <div class="upload-placeholder">
                    <div class="upload-symbol"></div>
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

    # ---------------------------------------------------------------
    # 02 Observed symptoms
    # ---------------------------------------------------------------

    with st.container(border=True):

        render_section_heading(
            "02",
            "Observed symptoms",
            "Describe what you have noticed during machine operation.",
        )

        symptoms = st.text_area(
            "Observed symptoms",
            value=result["symptoms"] if result else "",
            placeholder=(
                "Describe the symptoms observed during "
                "machine operation..."
            ),
            height=110,
            key="symptoms_input",
            label_visibility="collapsed",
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
    # ---------------------------------------------------------------
    # 03 Call to action
    # ---------------------------------------------------------------

    st.markdown(
        '<div class="workspace-actions"></div>',
        unsafe_allow_html=True,
    )

    generate = st.button(
        "Generate assessment",
        type="primary",
        use_container_width=True,
    )

    if generate:

        image_source = resolve_image_source(uploaded_image, result)

        if image_source is None:
            st.error("Upload a machine photograph before continuing.")

        elif not symptoms.strip():
            st.warning("Describe at least one observed symptom.")

        else:
            run_new_assessment(image_source, symptoms)

    # ---------------------------------------------------------------
    # Everything below appears in sequence under the inputs:
    # questions -> escalation / image review -> report
    # ---------------------------------------------------------------

    result = st.session_state.diagnostic_result

    if not result:
        return

    stage = result["stage"]

    if stage == "asking":
        render_questioning(result)
    elif stage == "escalate":
        render_escalation(result)
    elif stage == "image_review":
        render_image_review(result)
    elif stage in {"report", "verified"}:
        render_report(result, interactive=True)

# -------------------------------------------------------------------
# Page: Diagnostic history
# -------------------------------------------------------------------

def render_history():

    render_page_header(
        "DIAGNOSTIC HISTORY",
        "Diagnostic history",
        "Inspections that reached a report or an escalation are saved "
        "here. Open one to review its findings, evidence and "
        "technician verification.",
    )

    records = load_history()

    if not records:

        st.info(
            "No diagnostic history yet. Completed inspections will "
            "appear here."
        )

        return

    st.caption(f"{len(records)} saved inspection(s)")

    for record in records:

        label, verified = record_status_label(record)

        with st.container(border=True):

            text_column, action_column = st.columns(
                [4, 1],
                vertical_alignment="center",
            )

            with text_column:

                badge_class = (
                    "status-badge ok" if verified else "status-badge"
                )

                st.markdown(
                    f'<div class="hist-title">'
                    f'{html.escape(shorten(record.get("symptoms", ""), 110))}'
                    f'</div>'
                    f'<div class="hist-meta">'
                    f'{html.escape(record.get("created_at", "").replace("T", " "))}'
                    f' Â· {html.escape(record.get("filename", ""))}'
                    f'<span class="{badge_class}">{html.escape(label)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

            with action_column:

                st.button(
                    "Open",
                    key=f"open_{record['id']}",
                    use_container_width=True,
                    on_click=open_record,
                    args=(record["id"],),
                )

def render_record():

    record = load_record(st.session_state.selected_record)

    st.button(
        "Back to history",
        key="back_to_history",
        on_click=go_to,
        args=("history",),
    )

    if record is None:

        st.error("This inspection record could not be loaded.")
        return

    render_page_header(
        "DIAGNOSTIC HISTORY",
        "Inspection record",
        f"Saved {html.escape(record.get('created_at', '').replace('T', ' '))}. "
        "This is a read-only copy of the inspection.",
    )

    if record["stage"] == "escalate":
        render_escalation(record)

    elif record["stage"] in {"report", "verified"}:
        render_report(record, interactive=False)

    else:
        st.info("This inspection was not completed.")


# -------------------------------------------------------------------
# Page: Technical knowledge (search the knowledge base)
# -------------------------------------------------------------------

def render_knowledge():

    render_page_header(
        "TECHNICAL KNOWLEDGE",
        "Technical knowledge",
        "Search the technical documentation directly. Results are the "
        "same kind of passages Loomiq retrieves as evidence during a "
        "diagnosis.",
    )

    with st.container(border=True):

        render_section_heading(
            "?",
            "Search references",
            "Describe a component, symptom or fault in your own words.",
        )

        with st.form("knowledge_search_form"):

            query = st.text_input(
                "Search query",
                value=st.session_state.knowledge_query,
                placeholder="e.g. causes of excessive spindle vibration",
                label_visibility="collapsed",
            )
            searched = st.form_submit_button(
                "Search technical references",
                type="primary",
                use_container_width=True,
            )

    query = str(query or "").strip()
    normalized_query = normalize_query(query)
    if searched:

        if not query:

            st.warning("Enter a search query.")

        else:

            try:

                with st.spinner("Searching and validating technical evidence..."):

                    found = retrieve_chunks(
                        query=normalized_query,
                        top_k=3,
                        rerank=True,
                    )

                    if not isinstance(found, list):
                        raise ValueError(
                            "Retrieval must return a list of passages."
                        )

                    validation = validate_retrieved_evidence(normalized_query, found)

                st.session_state.knowledge_query = query
                st.session_state.knowledge_results = found
                st.session_state.knowledge_validation = validation

            except Exception as exc:

                st.session_state.knowledge_results = None
                st.session_state.knowledge_validation = None
                st.error(f"Search failed: {exc}")

    results = st.session_state.knowledge_results
    validation = st.session_state.knowledge_validation

    if results is None or validation is None:
        return

    st.markdown(
        f"### Results for {html.escape(st.session_state.knowledge_query)}"
    )
    if normalized_query != st.session_state.knowledge_query:
        st.caption(f"Corrected search query: {normalized_query}")

    if validation["domain_status"] == "out_of_domain":

        st.warning(
            "This query is outside LOOMIQ's ring-spinning diagnostic scope. "
            "Try a ring-frame component, symptom, or machinery fault."
        )
        return

    if validation["domain_status"] == "uncertain":

        st.info(
            "Please add specific ring-spinning machine or component context "
            "so the search can be assessed reliably."
        )
        return

    if validation["sufficiency_status"] != "sufficient":

        st.warning(validation["message"])
        return

    accepted_results = validation["accepted_evidence"]

    if accepted_results:

        st.success(
            f"{len(accepted_results)} passage(s) passed preliminary "
            "evidence validation."
        )

        for index, item in enumerate(accepted_results, start=1):

            render_evidence_reference(
                index,
                {**item, "chunk_id": item.get("chunk_id", "N/A")},
                expanded=(index == 1),
            )

        st.caption(
            "Validation is a preliminary rule-based check, not proof of "
            "technical correctness. Verify conclusions against the cited "
            "source documentation."
        )

    else:

        st.info("No accepted technical evidence was found for this query.")

# -------------------------------------------------------------------
# Page router
# -------------------------------------------------------------------

page = st.session_state.page

if page == "history":
    render_history()
elif page == "record":
    render_record()
elif page == "knowledge":
    render_knowledge()
else:
    render_current_diagnosis()

render_footer()