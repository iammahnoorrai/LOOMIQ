
"""Lightweight, transparent reranking for retrieved technical passages."""

import re


TECHNICAL_PHRASES = {
    "tension_variation": (
    "tension variation between spindles",
    "variation of spinning tension between spindles",
    "high variation of spinning tension between spindles",
    "yarn tension varies between spindles",
    "uneven yarn tension",
    "uneven tension",
    "spinning tension",
    "tension too high or too low",
    ),
    "spindle_vibration": (
        "spindle vibration",
        "spindle vibrations",
        "spindles and tubes",
    ),
    "ring_alignment": (
        "ring centering",
        "ring centring",
        "concentric to the spindle",
        "adjusted concentric to the spindle",
        "ring alignment",
    ),
    "yarn_breaks": (
    "causes of yarn breaks",
    "yarn breaks",
    "tension peaks and yarn breaks",
    "yarn break",
   ),
    "yarn_hairiness": (
        "causes of yarn hairiness",
        "yarn hairiness",
        "hairiness",
    ),
}


def normalize_text(text: str) -> str:
    """Normalize text for case-insensitive matching."""
    return re.sub(r"\s+", " ", text.casefold()).strip()



def technical_relevance_score(query: str, text: str) -> int:
    """Score relevant technical evidence using query concepts and text matches."""
    normalized_query = normalize_text(query)
    normalized_text = normalize_text(text)

    query_cues = {
        "tension_variation": ("tension", "spindle"),
        "spindle_vibration": ("vibration", "vibrations"),
        "ring_alignment": ("alignment", "centering", "centring", "concentric"),
        "yarn_breaks": ("yarn end break", "yarn breaks", "yarn break"),
        "yarn_hairiness": ("hairiness",),
    }

    score = 0

    for concept, evidence_phrases in TECHNICAL_PHRASES.items():
        query_mentions_concept = any(
            cue in normalized_query
            for cue in query_cues[concept]
        )

        if not query_mentions_concept:
            continue

        matched_phrases = [
            phrase
            for phrase in evidence_phrases
            if phrase in normalized_text
        ]

        if not matched_phrases:
            continue

        # Award one point for matching the concept and one for
        # additional distinct evidence, capped to avoid over-weighting it.
        score += min(2, len(matched_phrases))

    return score


def rerank_chunks(query: str, results: list[dict]) -> list[dict]:
    """Rank by technical relevance first, then semantic similarity."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    reranked = []

    for result in results:
        updated_result = dict(result)
        updated_result["technical_relevance_score"] = (
            technical_relevance_score(
                query,
                updated_result.get("text", ""),
            )
        )
        reranked.append(updated_result)

    reranked.sort(
        key=lambda result: (
            result["technical_relevance_score"],
            result.get("similarity", 0.0),
        ),
        reverse=True,
    )

    return reranked
