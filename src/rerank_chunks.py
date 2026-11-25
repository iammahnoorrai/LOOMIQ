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
    if not isinstance(text, str):
        raise ValueError("Text must be a string.")

    return re.sub(r"\s+", " ", text.casefold()).strip()


def technical_relevance_score(query: str, text: str) -> int:
    """Score technical relevance and useful component relationships."""

    normalized_query = normalize_text(query)
    normalized_text = normalize_text(text)

    query_cues = {
        "tension_variation": ("tension", "spindle"),
        "spindle_vibration": ("vibration", "vibrations"),
        "ring_alignment": (
            "alignment",
            "centering",
            "centring",
            "concentric",
        ),
        "yarn_breaks": (
            "yarn end break",
            "yarn breaks",
            "yarn break",
        ),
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

        if matched_phrases:
            score += min(2, len(matched_phrases))

    # Give additional priority to explicit bearing-vibration relationships.
    query_mentions_spindle_vibration = any(
        cue in normalized_query
        for cue in query_cues["spindle_vibration"]
    )

    bearing_relationships = (
        "spindle bearing in good condition",
        "spindle bearing condition",
        "spindle bearing should be in good condition",
        "bearing condition to avoid spindle vibration",
    )

    if query_mentions_spindle_vibration and any(
        phrase in normalized_text
        for phrase in bearing_relationships
    ):
        score += 4

    return score


def rerank_chunks(query: str, results: list[dict]) -> list[dict]:
    """Rank by technical relevance first, then semantic similarity."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must not be empty.")

    if not isinstance(results, list):
        raise ValueError("Results must be a list.")

    reranked = []

    for result in results:

        if not isinstance(result, dict):
            raise ValueError(
                "Each retrieval result must be a dictionary."
            )

        updated_result = dict(result)

        text = updated_result.get("text", "")

        if not isinstance(text, str):
            raise ValueError(
                "Retrieved chunk text must be a string."
            )

        similarity = updated_result.get("similarity", 0.0)

        if (
            isinstance(similarity, bool)
            or not isinstance(similarity, (int, float))
        ):
            raise ValueError(
                "Similarity score must be numeric."
            )

        updated_result["technical_relevance_score"] = (
            technical_relevance_score(query, text)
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
