import re


# Strong indicators of ring-spinning machinery and its components.
DOMAIN_TERMS = (
    "ring spinning",
    "ring frame",
    "ring frames",
    "spinning frame",
    "spinning machine",
    "spindle",
    "spindles",
    "traveller",
    "travelers",
    "travellers",
    "anti-balloon ring",
    "balloon control ring",
    "ring rail",
    "top roller",
    "bottom roller",
    "drafting system",
    "drafting zone",
    "apron",
    "aprons",
    "cradle",
    "cradles",
    "roving",
    "doffing",
    "comforspin",
    "ring alignment",
    "yarn end break",
    "yarn end breaks",
    "yarn breakage",
    "yarn breaks",
    "end break",
    "end breaks",
    "yarn hairiness",
    "traveller wear",
    "spindle vibration",
    "balloon instability",
    "fibre accumulation",
    "fiber accumulation",
)

OUT_OF_DOMAIN_TERMS = (
    "quantum theory",
    "quantum mechanics",
    "parallel universe",
    "parallel universes",
    "black hole",
    "particle physics",
    "astrophysics",
    "relativity theory",
)


# Each concept represents a technical topic, not proof of relevance.
CONCEPT_GROUPS = {
    "spindle": (
        "spindle",
        "spindles",
        "spindle assembly",
    ),
    "vibration": (
        "vibration",
        "vibrations",
        "vibrating",
        "vibratory",
    ),
    "yarn_break": (
    "yarn break",
    "yarn breaks",
    "yarn end break",
    "yarn end breaks",
    "end break",
    "end breaks",
    "yarn breakage",
),
    "traveller": (
        "traveller",
        "travellers",
        "traveler",
        "travelers",
    ),
    
    "drafting": (
        "drafting",
        "drafting system",
        "drafting zone",
    ),
    "bearing": (
        "bearing",
        "bearings",
    ),
    "tension": (
        "tension",
        "tension variation",
        "yarn tension",
    ),
    "hairiness": (
        "hairiness",
        "hairy yarn",
    ),
    "lubrication": (
        "lubrication",
        "lubricant",
        "lubricate",
        "lubricating",
    ),
    "temperature": (
        "temperature",
        "overheating",
        "overheated",
    ),
    "alignment": (
        "alignment",
        "misalignment",
        "aligned",
        "misaligned",
    ),
    "roller": (
        "roller",
        "rollers",
        "top roller",
        "bottom roller",
    ),
    "apron": (
        "apron",
        "aprons",
    ),
    "cradle": (
        "cradle",
        "cradles",
    ),
    "balloon": (
        "balloon",
        "ballooning",
        "balloon instability",
        "balloon control",
    ),
    "fibre_accumulation": (
        "fibre accumulation",
        "fiber accumulation",
        "fibre deposits",
        "fiber deposits",
        "fibre build-up",
        "fiber build-up",
    ),
    "neps": (
        "neps",
        "nep formation",
    ),
    "yarn_quality": (
        "yarn quality",
        "yarn irregularity",
        "yarn irregularities",
        "uneven yarn",
    ),
}


CAUSE_QUESTION_TERMS = (
    "cause",
    "causes",
    "caused",
    "why",
    "reason",
    "reasons",
    "result",
    "results",
)

NUMERIC_QUESTION_TERMS = (
    "how often",
    "how long",
    "how many hours",
    "what interval",
    "replacement interval",
    "service life",
    "life expectancy",
    "frequency",
    "duration",
    "recommended interval",
    "when should",
)

PROCEDURE_QUESTION_TERMS = (
    "how should",
    "how to",
    "how can",
    "how do",
    "how is",
    "inspect",
    "inspection",
    "check",
    "adjust",
    "replace",
    "replacement",
    "clean",
    "cleaning",
    "lubricate",
    "lubrication",
    "maintain",
    "maintenance",
    "procedure",
)

CAUSAL_PHRASES = (
    "caused by",
    "may be caused by",
    "can be caused by",
    "due to",
    "because of",
    "results from",
    "resulting from",
    "contributes to",
    "can cause",
    "may cause",
    "causes",
    "cause",
    "leads to",
    "can lead to",
    "may lead to",
    "result in",
    "results in",
)

NEGATED_CAUSAL_PATTERNS = (
    r"\bdoes not cause\b",
    r"\bdo not cause\b",
    r"\bdid not cause\b",
    r"\bnot caused by\b",
    r"\bis not due to\b",
    r"\bare not due to\b",
    r"\bcannot cause\b",
    r"\bcan not cause\b",
    r"\bnever causes\b",
    r"\bnot responsible for\b",
    r"\bno evidence\b.{0,50}\bcaus",
)

PROCEDURE_ACTIONS = (
    "inspect",
    "inspects",
    "inspected",
    "inspection",
    "check",
    "checks",
    "checked",
    "checking",
    "adjust",
    "adjusts",
    "adjusted",
    "replace",
    "replaces",
    "replaced",
    "replacement",
    "clean",
    "cleans",
    "cleaned",
    "cleaning",
    "lubricate",
    "lubricates",
    "lubricated",
    "lubrication",
    "maintain",
    "maintains",
    "maintained",
    "maintenance",
    "verify",
    "verified",
    "ensure",
    "ensures",
    "remove",
    "removed",
    "install",
    "installed",
    "measure",
    "measured",
)

INTERVAL_ACTIONS = (
    "replace",
    "replaced",
    "replacement",
    "replaceable",
    "service life",
    "life expectancy",
    "every",
    "after",
    "interval",
    "intervals",
    "once per",
    "once every",
)

NUMBER_WITH_TIME_UNIT = re.compile(
    r"\b\d+(?:\.\d+)?\s*"
    r"(?:seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|"
    r"months?|years?|cycles?|operating hours?)\b",
    re.IGNORECASE,
)


def _normalize(text):
    """Normalize text for consistent phrase matching."""
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = text.replace("-", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _sentences(text):
    """Split text into simple sentence-level units."""
    if not isinstance(text, str):
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?;])\s+", text)
        if sentence.strip()
    ]


def _contains_term(text, terms):
    """Check whether at least one phrase occurs in normalized text."""
    normalized = _normalize(text)
    return any(_normalize(term) in normalized for term in terms)


def _matched_concepts(text):
    """Return the technical concepts found in a text passage."""
    normalized = _normalize(text)

    return {
        concept
        for concept, terms in CONCEPT_GROUPS.items()
        if any(re.search(r"(?<!\w)" + re.escape(_normalize(term)) + r"(?!\w)", normalized) for term in terms)
    }


def classify_domain(query):
    """
    Classify whether a question belongs to ring-spinning diagnostics.

    Generic textile or yarn references alone are not sufficient.
    """
    normalized = _normalize(query)

    if not normalized:
        return {
            "status": "uncertain",
            "reason": "The query is empty or contains no usable text.",
        }

    if _contains_term(normalized, OUT_OF_DOMAIN_TERMS):
        return {
            "status": "out_of_domain",
            "reason": "The query concerns a subject outside ring-spinning diagnostics.",
        }

    if _contains_term(normalized, DOMAIN_TERMS):
        return {
            "status": "in_domain",
            "reason": "The query contains a recognizable ring-spinning machine, component, or diagnostic topic.",
        }

    return {
        "status": "uncertain",
        "reason": (
            "The query does not contain enough specific ring-spinning "
            "context to establish diagnostic relevance."
        ),
    }


def assess_passage_relevance(query, passage):
    """
    Assess whether a passage discusses the concepts requested by the query.

    Concepts must occur together within at least one sentence.
    """
    query_concepts = _matched_concepts(query)

    if not isinstance(passage, str) or not passage.strip():
        return {
            "status": "irrelevant",
            "reason": "The passage contains no usable text.",
            "matched_concepts": [],
        }

    if not query_concepts:
        return {
            "status": "not_evaluated",
            "reason": "The query does not contain recognizable technical concepts.",
            "matched_concepts": [],
        }

    best_matches = set()

    for sentence in _sentences(passage):
        sentence_concepts = _matched_concepts(sentence)
        matches = query_concepts.intersection(sentence_concepts)

        if len(matches) > len(best_matches):
            best_matches = matches

        # For a focused query, all requested concepts must occur
        # together in the same sentence.
        if query_concepts.issubset(sentence_concepts):
            return {
                "status": "relevant",
                "reason": "The requested technical concepts occur together in the same sentence.",
                "matched_concepts": sorted(query_concepts),
            }

    if best_matches:
        return {
            "status": "partially_relevant",
            "reason": (
                "The passage mentions some requested concepts, but does not "
                "connect all of them within the same sentence."
            ),
            "matched_concepts": sorted(best_matches),
        }

    return {
        "status": "irrelevant",
        "reason": "The passage does not contain the requested technical concepts.",
        "matched_concepts": [],
    }


def _question_type(query):
    """Identify the kind of answer the question requires."""
    normalized = _normalize(query)

    if _contains_term(normalized, NUMERIC_QUESTION_TERMS):
        return "numeric"

    if _contains_term(normalized, PROCEDURE_QUESTION_TERMS):
        return "procedure"

    if _contains_term(normalized, CAUSE_QUESTION_TERMS):
        return "cause"

    return "general"


def _has_positive_causal_statement(sentence):
    """Check for causal language while rejecting obvious negation."""
    normalized = _normalize(sentence)

    if any(
        re.search(pattern, normalized)
        for pattern in NEGATED_CAUSAL_PATTERNS
    ):
        return False

    return _contains_term(normalized, CAUSAL_PHRASES)

def _numeric_evidence_is_sufficient(query, evidence_text):
    """
    Require the component, machine context, replacement relationship,
    and time value to occur in the same sentence.
    """
    query_concepts = _matched_concepts(query)

    # Identify whether the question explicitly requires ring-frame context.
    requires_ring_frame_context = _contains_term(
        query,
        (
            "ring frame",
            "ring spinning frame",
        ),
    )

    for sentence in _sentences(evidence_text):
        sentence_concepts = _matched_concepts(sentence)

        if not query_concepts.issubset(sentence_concepts):
            continue

        # Do not accept generic bearing evidence for a ring-frame question.
        if requires_ring_frame_context and not _contains_term(
            sentence,
            (
                "ring frame",
                "ring spinning frame",
            ),
        ):
            continue

        if not _contains_term(sentence, INTERVAL_ACTIONS):
            continue

        if NUMBER_WITH_TIME_UNIT.search(sentence):
            return True

    return False

def _has_explicit_cause_heading(query, evidence_text):
    """
    Recognize technical-manual cause lists introduced by headings
    such as 'Causes of yarn hairiness'.
    """
    query_concepts = _matched_concepts(query)
    normalized = _normalize(evidence_text)

    heading = re.search(
        r"\bcauses?\s+of\s+(.{1,120}?)(?=•)",
        normalized,
    )

    if not heading:
        return False

    heading_concepts = _matched_concepts(heading.group(1))

    if not query_concepts.issubset(heading_concepts):
        return False

    # Examine the list introduced by the heading.
    cause_list = normalized[heading.end():]

    # Avoid treating corrective-action instructions as causes.
    cause_list = re.split(
        r"\bcorrective action\b",
        cause_list,
        maxsplit=1,
    )[0]

    list_items = [
        item.strip()
        for item in cause_list.split("•")
        if item.strip()
    ]

    return bool(list_items)

def _cause_evidence_is_sufficient(query, evidence_text):
    """
    Require a positive causal statement in the correct direction.

    For a cause question, the queried concepts must appear on the
    effect side of the causal relationship.
    """
    query_concepts = _matched_concepts(query)
    if _has_explicit_cause_heading(query, evidence_text):
     return True

    passive_causal_phrases = (
        "may be caused by",
        "can be caused by",
        "caused by",
        "results from",
        "resulting from",
        "due to",
        "because of",
    )

    active_causal_phrases = (
        "contributes to",
        "can lead to",
        "may lead to",
        "leads to",
        "results in",
        "result in",
        "can cause",
        "may cause",
        "causes",
        "cause",
    )

    for sentence in _sentences(evidence_text):
        normalized = _normalize(sentence)

        if not query_concepts.issubset(_matched_concepts(normalized)):
            continue

        if not _has_positive_causal_statement(normalized):
            continue

        # Passive construction: the queried effect appears before the phrase.
        for phrase in passive_causal_phrases:
            if phrase in normalized:
                effect_side, _ = normalized.split(phrase, 1)
                if query_concepts.issubset(_matched_concepts(effect_side)):
                    return True

        # Active construction: the queried effect appears after the phrase.
        for phrase in active_causal_phrases:
            pattern = rf"\b{re.escape(phrase)}\b"

            for match in re.finditer(pattern, normalized):
                effect_side = normalized[match.end():].lstrip()

                if phrase in ("cause", "causes") and effect_side.startswith("of "):
                    continue

                if query_concepts.issubset(_matched_concepts(effect_side)):
                    return True

    return False


def _procedure_evidence_is_sufficient(query, evidence_text):
    """Require a relevant component and maintenance action in one sentence."""
    query_concepts = _matched_concepts(query)

    for sentence in _sentences(evidence_text):
        sentence_concepts = _matched_concepts(sentence)

        if not query_concepts.issubset(sentence_concepts):
            continue

        if _contains_term(sentence, PROCEDURE_ACTIONS):
            return True

    return False


def assess_evidence_sufficiency(query, evidence):
    """
    Assess sufficiency independently for each retrieved passage.
    Separate chunks must never be combined to manufacture sufficiency.
    """
    if not isinstance(evidence, list):
        evidence = []

    usable_evidence = [
        item for item in evidence
        if isinstance(item, dict)
        and isinstance(item.get("text"), str)
        and item["text"].strip()
    ]

    if not usable_evidence:
        return {
            "status": "insufficient",
            "reason": "No relevant evidence is available.",
        }

    question_type = _question_type(query)

    if question_type == "numeric":
        sufficient = any(
            _numeric_evidence_is_sufficient(query, item["text"])
            for item in usable_evidence
        )
        reason = (
            "At least one passage connects the requested component, "
            "replacement or interval relationship, and a time value."
            if sufficient
            else "No individual passage connects the requested component, "
            "replacement or interval relationship, and a time value."
        )

    elif question_type == "cause":
        sufficient = any(
            _cause_evidence_is_sufficient(query, item["text"])
            for item in usable_evidence
        )
        reason = (
            "At least one passage contains a positive causal statement "
            "connected to the requested technical concepts."
            if sufficient
            else "No individual passage establishes a relevant positive "
            "causal statement."
        )

    elif question_type == "procedure":
        sufficient = any(
            _procedure_evidence_is_sufficient(query, item["text"])
            for item in usable_evidence
        )
        reason = (
            "At least one passage connects the requested technical concepts "
            "with a maintenance or inspection action."
            if sufficient
            else "No individual passage connects the requested technical "
            "concepts with a relevant procedure or action."
        )

    else:
        sufficient = True
        reason = (
            "Relevant passages are available for further interpretation. "
            "This preliminary check does not establish factual correctness."
        )

    return {
        "status": "sufficient" if sufficient else "insufficient",
        "reason": reason,
    }


def validate_retrieved_evidence(query, evidence):
    """
    Validate retrieved passages through domain, relevance, and sufficiency
    checks.

    Only relevant and sufficient passages are returned as accepted evidence.
    """
    if not isinstance(evidence, list):
        evidence = []

    domain = classify_domain(query)

    result = {
        "domain_status": domain["status"],
        "domain_reason": domain["reason"],
        "relevance_status": "not_evaluated",
        "sufficiency_status": "not_evaluated",
        "sufficiency_reason": "Evidence validation was not completed.",
        "accepted_evidence": [],
        "relevant_evidence": [],
        "rejected_evidence": [],
        "passage_assessments": [],
        "message": "",
    }

    if domain["status"] != "in_domain":
        result["message"] = (
            "The query cannot be validated as a ring-spinning diagnostic question. "
            "Please provide more specific machine or component context."
        )

        for item in evidence or []:
            result["rejected_evidence"].append({
                "evidence": item,
                "reason": "The query domain is not established.",
            })

        return result

    relevant_evidence = []

    for item in evidence:
        if not isinstance(item, dict):
            result["rejected_evidence"].append({
                "evidence": item,
                "reason": "The retrieved evidence record is not a dictionary.",
            })
            continue

        passage = item.get("text")

        if not isinstance(passage, str) or not passage.strip():
            result["rejected_evidence"].append({
                "evidence": item,
                "reason": "The evidence record has no usable passage text.",
            })
            continue

        assessment = assess_passage_relevance(query, passage)

        result["passage_assessments"].append({
            "chunk_id": item.get("chunk_id"),
            "relevance_status": assessment["status"],
            "reason": assessment["reason"],
            "matched_concepts": assessment["matched_concepts"],
        })

        if assessment["status"] == "relevant":
            relevant_evidence.append(item)
        else:
            result["rejected_evidence"].append({
                "evidence": item,
                "reason": assessment["reason"],
            })

    result["relevant_evidence"] = relevant_evidence

    if relevant_evidence:
        result["relevance_status"] = "relevant"
    elif result["passage_assessments"]:
        statuses = {
            item["relevance_status"]
            for item in result["passage_assessments"]
        }

        result["relevance_status"] = (
            "partially_relevant"
            if "partially_relevant" in statuses
            else "irrelevant"
        )
    else:
        result["relevance_status"] = "irrelevant"

    
    # -----------------------------------------------------
    # Assess sufficiency independently for every passage
    # -----------------------------------------------------

    sufficient_evidence = []

    for item in relevant_evidence:

        passage_sufficiency = assess_evidence_sufficiency(
            query,
            [item],
        )

        chunk_id = item.get("chunk_id")

        for assessment in result["passage_assessments"]:
            if assessment["chunk_id"] == chunk_id:
                assessment["sufficiency_status"] = (
                    passage_sufficiency["status"]
                )
                assessment["sufficiency_reason"] = (
                    passage_sufficiency["reason"]
                )
                break

        if passage_sufficiency["status"] == "sufficient":

            sufficient_evidence.append(item)

        else:

            result["rejected_evidence"].append({
                "evidence": item,
                "reason": passage_sufficiency["reason"],
            })

    # -----------------------------------------------------
    # Final evidence decision
    # -----------------------------------------------------

    result["accepted_evidence"] = sufficient_evidence

    if sufficient_evidence:

        result["sufficiency_status"] = "sufficient"

        result["sufficiency_reason"] = (
            "At least one individual relevant passage provides "
            "sufficient evidence to answer the question."
        )

        result["message"] = (
            "Relevant evidence passed the preliminary sufficiency checks. "
            "Verify the source passages before relying on technical conclusions."
        )

    else:

        result["sufficiency_status"] = "insufficient"

        result["sufficiency_reason"] = (
            "No individual relevant passage provides sufficient evidence "
            "to answer the question."
        )

        result["message"] = (
            "Relevant passages were found, but they do not provide sufficient "
            "evidence to answer the question reliably."
        )

    return result
