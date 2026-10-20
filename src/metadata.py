
"""Rule-based metadata suggestions and validation for diagnostic-agent chunks."""

import re
from typing import Any


# ==================================================
# 1. Allowed metadata values
# ==================================================

ALLOWED_CONTENT_TYPES = {
    "technical_explanation",
    "procedure",
    "recommendation",
    "table",
    "measurement",
    "unknown",
}

ALLOWED_MACHINE_CONTEXTS = {
    "ring_spinning",
    "rotor_spinning",
    "general_spinning",
    "unknown",
}

ALLOWED_EVIDENCE_TYPES = {
    "fault",
    "cause",
    "remedy",
    "measurement",
    "maintenance_guidance",
    "general",
    "unknown",
}

ALLOWED_CLASSIFICATION_STATUSES = {
    "suggested",
    "reviewed",
    "verified",
}

ALLOWED_TOPICS = {
    "yarn_breaks",
    "hairiness",
    "neps",
    "thin_places",
    "thick_places",
    "yarn_unevenness",
    "maintenance",
    "fiber_processing",
    "drafting",
    "twist",
    "yarn_strength",
    "unknown",
}

REQUIRED_CHUNK_FIELDS = {
    "chunk_id",
    "source_file",
    "source_path",
    "pdf_page",
    "chunk_number",
    "text",
}

REQUIRED_METADATA_FIELDS = {
    "content_type",
    "machine_context",
    "topic",
    "evidence_type",
    "classification_status",
    "limitations",
}

DEFAULT_LIMITATIONS = [
    "Automatically generated metadata requires human review.",
    "A textual match does not prove a machine fault or its cause.",
    "Source context must be checked before diagnostic use.",
]


# ==================================================
# 2. Text normalization and matching
# ==================================================

def normalize_text(text: str) -> str:
    """Normalize whitespace and case for rule-based matching."""
    if not isinstance(text, str):
        return ""

    return re.sub(r"\s+", " ", text).strip().lower()


def contains_term(text: str, term: str) -> bool:
    """Match a complete word or phrase, rather than part of a word."""
    if not isinstance(text, str) or not isinstance(term, str):
        return False

    if not term:
        return False

    pattern = r"(?<!\w)" + re.escape(term.lower()) + r"(?!\w)"
    return re.search(pattern, text.lower()) is not None


def contains_any(text: str, terms: tuple[str, ...]) -> bool:
    """Return True when at least one complete term or phrase is present."""
    return any(contains_term(text, term) for term in terms)


# ==================================================
# 3. Table-of-contents detection
# ==================================================

def looks_like_table_of_contents(text: str) -> bool:
    """Detect explicit or flattened table-of-contents text."""
    if not isinstance(text, str) or not text.strip():
        return False

    normalized = normalize_text(text)

    explicit_markers = (
        "table of contents",
        "list of contents",
    )

    if any(marker in normalized for marker in explicit_markers):
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    numbered_lines = sum(
        bool(
            re.match(
                r"^(?:chapter\s+)?\d+(?:\.\d+)*\.?\s+\S+",
                line,
                flags=re.IGNORECASE,
            )
        )
        for line in lines
    )

    if numbered_lines >= 4:
        return True

    # PDF extraction can flatten a contents page into one long line.
    page_number_entries = re.findall(
        r"\b[A-Za-z][A-Za-z0-9()&/.,'’\- ]{2,}?"
        r"\s+\d{1,3}(?=\s|$)",
        normalized,
    )

    return len(page_number_entries) >= 8


# ==================================================
# 4. Topic suggestions
# ==================================================

TOPIC_RULES = {
    "yarn_breaks": (
        "yarn break",
        "yarn breaks",
        "end break",
        "end breaks",
        "ends down",
        "end-down",
    ),
    "hairiness": (
        "hairiness",
        "yarn hair",
        "hairy yarn",
    ),
    "neps": (
        "neps",
        "nep count",
        "nep content",
    ),
    "thin_places": (
        "thin place",
        "thin places",
        "thin spots",
    ),
    "thick_places": (
        "thick place",
        "thick places",
        "thick spots",
    ),
    "yarn_unevenness": (
        "yarn unevenness",
        "yarn irregularity",
        "mass variation",
        "coefficient of variation",
        "cvm",
    ),
    "maintenance": (
        "maintenance",
        "lubrication",
        "wear of the traveler",
        "traveler wear",
        "service interval",
        "replacement interval",
    ),
    "fiber_processing": (
        "fiber processing",
        "fibre processing",
        "fiber properties",
        "fibre properties",
        "short fiber content",
        "staple length",
    ),
    "drafting": (
        "drafting",
        "drafting force",
        "drafting roller",
        "drafting rollers",
    ),
    "twist": (
        "yarn twist",
        "twist multiplier",
        "twist factor",
        "twist level",
    ),
    "yarn_strength": (
        "yarn strength",
        "breaking strength",
        "tensile strength",
        "elongation at break",
    ),
}


def suggest_topic(text: str) -> str:
    """Suggest a topic only when exactly one topic is indicated."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    if looks_like_table_of_contents(text):
        return "unknown"

    normalized = normalize_text(text)

    # A general mention of yarn breaks is a symptom, not enough
    # context to assign a specific technical topic.
    generic_yarn_break_terms = (
        "yarn break",
        "yarn breaks",
        "end break",
        "end breaks",
        "ends down",
        "end-down",
    )

    if normalized in generic_yarn_break_terms:
        return "unknown"

    matched_topics = [
        topic
        for topic, terms in TOPIC_RULES.items()
        if contains_any(normalized, terms)
    ]

    if len(matched_topics) != 1:
        return "unknown"

    return matched_topics[0]

# ==================================================
# 5. Content-type suggestions
# ==================================================

def suggest_content_type(text: str) -> str:
    """Suggest content type using explicit, conservative textual cues."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    normalized = normalize_text(text)

    if looks_like_table_of_contents(text):
        return "unknown"

    # Avoid identifying short title and cover passages as technical content.
    cover_markers = (
        "processing indian raw cotton",
        "processing of polyester fibers",
        "processing of micro polyester fibers",
        "short staple manual products technology application",
    )

    if len(normalized) < 250 and any(
        marker in normalized for marker in cover_markers
    ):
        return "unknown"

    procedure_markers = (
        "step 1",
        "step 2",
        "procedure:",
        "how to ",
    )

    if any(marker in normalized for marker in procedure_markers):
        return "procedure"

    recommendation_markers = (
        "it is recommended",
        "we recommend",
        "recommendation:",
        "should be adjusted",
        "should be checked",
    )

    if any(marker in normalized for marker in recommendation_markers):
        return "recommendation"

    table_markers = (
        "table ",
        "table:",
        "parameter |",
    )

    if any(marker in normalized for marker in table_markers):
        return "table"

    measurement_markers = (
        "hairiness:",
        "neps:",
        "thin places:",
        "thick places:",
        "measurement:",
    )

    if any(marker in normalized for marker in measurement_markers):
        return "measurement"

    # A passage must contain an explicit explanatory cue.
    # Passage length alone is not evidence of technical meaning.
    explanation_markers = (
        "explains how",
        "explains why",
        "this explains",
        "can be explained by",
        "is explained by",
        "is determined by",
        "depends on",
        "as a result of",
        "the reason for",
    )

    if any(marker in normalized for marker in explanation_markers):
        return "technical_explanation"

    return "unknown"


# ==================================================
# 6. Machine-context suggestions
# ==================================================

def suggest_machine_context(text: str) -> str:
    """Suggest machine context only when one supported context is explicit."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    normalized = normalize_text(text)

    # Compact spinning is not a separate supported context category.
    compact_terms = (
        "compact spinning",
        "compact-spinning",
        "comforspin",
    )

    if contains_any(normalized, compact_terms):
        return "unknown"

    # Comparisons between ring and rotor systems remain ambiguous.
    combined_terms = (
        "ring and rotor spinning",
        "rotor and ring spinning",
        "ring and rotor systems",
        "rotor and ring systems",
    )

    if any(term in normalized for term in combined_terms):
        return "unknown"

    ring_terms = (
        "ring spinning",
        "ring-spinning",
        "ring spinning machine",
    )

    rotor_terms = (
        "rotor spinning",
        "rotor-spinning",
        "open-end rotor spinning",
    )

    has_ring = contains_any(normalized, ring_terms)
    has_rotor = contains_any(normalized, rotor_terms)

    if has_ring and has_rotor:
        return "unknown"

    if has_ring:
        return "ring_spinning"

    if has_rotor:
        return "rotor_spinning"

    return "unknown"


# ==================================================
# 7. Evidence-type suggestions
# ==================================================

def suggest_evidence_type(text: str) -> str:
    """Suggest evidence type only when explicit textual cues support it."""
    if not isinstance(text, str) or not text.strip():
        return "unknown"

    if looks_like_table_of_contents(text):
        return "unknown"

    normalized = normalize_text(text)

    maintenance_terms = (
        "lubrication",
        "maintenance",
        "service interval",
        "wear of the traveler",
        "traveler wear",
    )

    if contains_any(normalized, maintenance_terms):
        return "maintenance_guidance"

    measurement_terms = (
        "measured value",
        "measurement result",
        "hairiness:",
        "neps:",
        "thin places:",
        "thick places:",
        "coefficient of variation",
        "cvm",
    )

    if contains_any(normalized, measurement_terms):
        return "measurement"

    remedy_terms = (
        "corrective action",
        "to eliminate the fault",
        "should be adjusted",
        "should be checked",
        "it is recommended",
        "we recommend",
    )

    if contains_any(normalized, remedy_terms):
        return "remedy"

    cause_terms = (
        "caused by",
        "is caused by",
        "due to",
        "results from",
        "the reason for",
    )

    if contains_any(normalized, cause_terms):
        return "cause"

    # A symptom such as a yarn break is not automatically a diagnosed fault.
    fault_terms = (
        "fault condition",
        "machine fault",
        "fault was detected",
        "fault has occurred",
        "fault occurred",
        "diagnosed fault",
    )

    if contains_any(normalized, fault_terms):
        return "fault"

    return "unknown"


# ==================================================
# 8. Metadata creation
# ==================================================

def create_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """Preserve original chunk fields and append suggested metadata."""
    if not isinstance(chunk, dict):
        raise TypeError("Chunk must be a dictionary.")

    missing_fields = REQUIRED_CHUNK_FIELDS - chunk.keys()

    if missing_fields:
        raise ValueError(
            "Chunk is missing required fields: "
            + ", ".join(sorted(missing_fields))
        )

    text = chunk.get("text")

    if not isinstance(text, str) or not text.strip():
        raise ValueError("Chunk text must be a non-empty string.")

    metadata = dict(chunk)

    metadata.update(
        {
            "content_type": suggest_content_type(text),
            "machine_context": suggest_machine_context(text),
            "topic": suggest_topic(text),
            "evidence_type": suggest_evidence_type(text),
            "classification_status": "suggested",
            "limitations": DEFAULT_LIMITATIONS.copy(),
        }
    )

    return metadata


# ==================================================
# 9. Metadata validation
# ==================================================

def validate_metadata(metadata: dict[str, Any]) -> list[str]:
    """
    Return schema validation errors.

    An empty list means schema validation passed, not that classifications
    are factually verified.
    """
    if not isinstance(metadata, dict):
        return ["Metadata must be a dictionary."]

    errors = []
    required_fields = REQUIRED_CHUNK_FIELDS | REQUIRED_METADATA_FIELDS

    missing_fields = required_fields - metadata.keys()

    for field in sorted(missing_fields):
        errors.append(f"Missing required field: {field}")

    for field in ("chunk_id", "source_file", "source_path"):
        if field in metadata:
            value = metadata[field]

            if not isinstance(value, str) or not value.strip():
                errors.append(f"{field} must be a non-empty string.")

    if "text" in metadata:
        if (
            not isinstance(metadata["text"], str)
            or not metadata["text"].strip()
        ):
            errors.append("text must be a non-empty string.")

    if "pdf_page" in metadata:
        page = metadata["pdf_page"]

        if (
            isinstance(page, bool)
            or not isinstance(page, int)
            or page < 1
        ):
            errors.append("pdf_page must be a positive integer.")

    if "chunk_number" in metadata:
        number = metadata["chunk_number"]

        if (
            isinstance(number, bool)
            or not isinstance(number, int)
            or number < 1
        ):
            errors.append("chunk_number must be a positive integer.")

    allowed_fields = (
        ("content_type", ALLOWED_CONTENT_TYPES),
        ("machine_context", ALLOWED_MACHINE_CONTEXTS),
        ("topic", ALLOWED_TOPICS),
        ("evidence_type", ALLOWED_EVIDENCE_TYPES),
        ("classification_status", ALLOWED_CLASSIFICATION_STATUSES),
    )

    for field, allowed_values in allowed_fields:
        if field in metadata and metadata[field] not in allowed_values:
            errors.append(f"Invalid {field}: {metadata[field]!r}")

    if "limitations" in metadata:
        limitations = metadata["limitations"]

        if not isinstance(limitations, list):
            errors.append("limitations must be a list.")
        elif not all(isinstance(item, str) for item in limitations):
            errors.append("Every limitation must be a string.")

    return errors
