import json
import re



# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

MAX_DIAGNOSTIC_QUESTIONS = 3

INITIAL_MAX_TOKENS = 1200
RETRY_MAX_TOKENS = 1800

MAX_GENERATION_ATTEMPTS = 2

ALLOWED_STATUSES = {
    "continue",
    "ready_for_retrieval",
    "escalate",
}


# -------------------------------------------------------------------
# JSON parsing
# -------------------------------------------------------------------

def parse_diagnostic_response(content):
    """
    Parse the diagnostic model response as a JSON object.

    Supports optional Markdown code fences as a fallback.
    """

    if not content or not isinstance(content, str):
        raise ValueError(
            "LLM returned an empty diagnostic response."
        )

    content = content.strip()

    # Remove accidental Markdown code fences.
    if content.startswith("```"):

        content = re.sub(
            r"^```(?:json)?\s*",
            "",
            content,
            flags=re.IGNORECASE,
        )

        content = re.sub(
            r"\s*```$",
            "",
            content,
        )

    try:
        result = json.loads(content)

    except json.JSONDecodeError as exc:
        print("\n" + "=" * 80)
        print("INVALID JSON FROM DIAGNOSTIC MODEL")
        print("=" * 80)

        print(f"Error: {exc}")
        print(f"Response length: {len(content)} characters")
        print(f"Error position: {exc.pos}")

        start = max(0, exc.pos - 200)
        end = min(len(content), exc.pos + 200)

        print("\nRAW RESPONSE AROUND ERROR:")
        print(repr(content[start:end]))

        print("=" * 80 + "\n")

        raise

    if not isinstance(result, dict):
        raise ValueError(
            "Diagnostic response must be a JSON object."
        )

    return result


# -------------------------------------------------------------------
# Information gap normalization
# -------------------------------------------------------------------

def normalize_information_gaps(value):
    """
    Validate and normalize information_gaps as a list of non-empty strings.
    """

    if not isinstance(value, list):
        raise ValueError(
            "Information gaps must be a list of strings."
        )

    if not all(
        isinstance(gap, str) and gap.strip()
        for gap in value
    ):
        raise ValueError(
            "Information gaps must contain only non-empty strings."
        )

    return [gap.strip() for gap in value]


# -------------------------------------------------------------------
# Question validation
# -------------------------------------------------------------------

def validate_next_question(value, validated_history):
    """
    Validate the next question and prevent exact repetition.
    """

    if not isinstance(value, dict):
        raise ValueError(
            "The next question is missing."
        )

    question = value.get("question")
    reason = value.get("reason")

    if not isinstance(question, str) or not question.strip():
        raise ValueError(
            "The next question is invalid."
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "The next question reason is invalid."
        )

    question = question.strip()
    reason = reason.strip()

    previous_questions = {
        item["question"].casefold()
        for item in validated_history
    }

    if question.casefold() in previous_questions:
        raise ValueError(
            "The agent repeated a previous question."
        )

    return {
        "question": question,
        "reason": reason,
    }


# -------------------------------------------------------------------
# LLM JSON generation with controlled retry
# -------------------------------------------------------------------

def request_diagnostic_json(
    client,
    model,
    system_prompt,
    context,
):
    """
    Request structured JSON from the model.

    Uses prompt-based JSON generation and retries once
    when the response is malformed, incomplete, or invalid.
    """

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": json.dumps(
                context,
                ensure_ascii=False,
            ),
        },
    ]

    last_error = None

    for attempt in range(1, MAX_GENERATION_ATTEMPTS + 1):

        max_tokens = (
            INITIAL_MAX_TOKENS
            if attempt == 1
            else RETRY_MAX_TOKENS
        )

        print(
            f"\nDiagnostic generation attempt "
            f"{attempt}/{MAX_GENERATION_ATTEMPTS}"
        )

        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0.1,
                max_tokens=max_tokens,
            )

            # -------------------------------------------------------
            # Inspect the actual LM Studio API response
            # -------------------------------------------------------

            print("\n" + "=" * 70)
            print("LOOMIQ DIAGNOSTIC API RESPONSE")
            print("=" * 70)

            print("Response ID:", getattr(response, "id", None))
            print("Model:", getattr(response, "model", None))

            if not response.choices:
                raise ValueError(
                    "The diagnostic model returned no choices."
                )

            choice = response.choices[0]
            message = choice.message

            refusal = getattr(message, "refusal", None)

            if isinstance(refusal, str) and refusal.strip():
               raise ValueError(
               f"Diagnostic model refused the request: {refusal}"
            )

            print("Finish reason:", choice.finish_reason)
            print("Message role:", message.role)
            print("Message content:", repr(message.content))
            print("Refusal:", refusal)
            print("Tool calls:", getattr(message, "tool_calls", None))

            print("=" * 70 + "\n")

            # -------------------------------------------------------
            # Validate completion
            # -------------------------------------------------------

            finish_reason = choice.finish_reason
            content = message.content

            if finish_reason not in {"stop", "length"}:
                raise ValueError(
                    f"Unexpected diagnostic completion reason: "
                    f"{finish_reason}"
                )

            if finish_reason == "length":
                last_error = ValueError(
                    "Diagnostic response reached its output token limit."
                )

                print(
                    "Diagnostic response was truncated. "
                    "Retrying with a larger output budget."
                )

                continue

            if not content or not content.strip():
                last_error = ValueError(
                    "The diagnostic model returned an empty response."
                )

                print("Diagnostic model returned empty content.")

                if attempt < MAX_GENERATION_ATTEMPTS:
                    print("Retrying generation once.")
                    continue

                raise last_error

            # -------------------------------------------------------
            # Parse and validate JSON
            # -------------------------------------------------------

            try:
                result = parse_diagnostic_response(content)
                return result

            except ValueError as exc:
                last_error = exc

                if attempt < MAX_GENERATION_ATTEMPTS:
                    print(
                        "Diagnostic JSON was invalid. "
                        "Retrying generation once."
                    )
                    continue

                raise

        except ValueError:
            raise

        except Exception as exc:
            raise RuntimeError(
                f"Diagnostic model request failed: {exc}"
            ) from exc

    error_details = (
        str(last_error)
        if last_error is not None
        else "No valid response was received."
    )

    raise ValueError(
        "Diagnostic model failed to generate a valid JSON response "
        f"after {MAX_GENERATION_ATTEMPTS} attempts. "
        f"Last error: {error_details}"
    )
# -------------------------------------------------------------------
# Adaptive diagnostic questioning
# -------------------------------------------------------------------

def generate_next_question(
    client,
    model,
    symptoms,
    visual_analysis,
    conversation_history=None,
    max_questions=MAX_DIAGNOSTIC_QUESTIONS,
):
    """
    Decide whether to ask one more diagnostic question,
    begin evidence retrieval, or escalate to human investigation.

    Each decision considers the complete diagnostic conversation.
    """

    if not isinstance(symptoms, str) or not symptoms.strip():
        raise ValueError(
            "Symptoms are required."
        )

    if not isinstance(visual_analysis, dict):
        raise ValueError(
            "Visual analysis must be a dictionary."
        )

    if (
        isinstance(max_questions, bool)
        or not isinstance(max_questions, int)
        or not 1 <= max_questions <= MAX_DIAGNOSTIC_QUESTIONS
    ):
        raise ValueError(
            "Maximum questions must be between 1 and 3."
        )

    if conversation_history is None:
        conversation_history = []

    if not isinstance(conversation_history, list):
        raise ValueError(
            "Conversation history must be a list."
        )

    # Validate the complete conversation history.
    validated_history = []

    for item in conversation_history:

        if not isinstance(item, dict):
            raise ValueError(
                "Invalid conversation history item."
            )

        question = item.get("question")
        answer = item.get("answer")

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            raise ValueError(
                "Each conversation item needs a question and answer."
            )

        validated_history.append({
            "question": question.strip(),
            "answer": answer.strip(),
        })

    questions_asked = len(validated_history)

    if questions_asked > max_questions:
        raise ValueError(
            "Question limit has already been exceeded."
        )

    # Do not call the LLM after the question limit is reached.
    if questions_asked >= max_questions:

        return {
            "status": "ready_for_retrieval",
            "next_question": None,
            "reason": (
                "The maximum number of diagnostic questions "
                "has been reached."
            ),
            "information_gaps": [],
        }

    # ----------------------------------------------------------------
    # Prepare diagnostic context
    # ----------------------------------------------------------------

    context = {
        "reported_symptoms": symptoms.strip(),

        "visual_findings": {
            "image_description": visual_analysis.get(
                "image_description", ""
            ),
            "detected_components": visual_analysis.get(
                "detected_components", []
            ),
            "visible_conditions": visual_analysis.get(
                "visible_conditions", []
            ),
            "possible_visual_abnormalities": visual_analysis.get(
                "possible_visual_abnormalities", []
            ),
            "limitations": visual_analysis.get(
                "limitations", []
            ),
        },

        "conversation_history": validated_history,

        "questions_already_answered": questions_asked,
        "questions_remaining": max_questions - questions_asked,
        "maximum_questions": max_questions,
    }

    # ----------------------------------------------------------------
    # Diagnostic system prompt
    # ----------------------------------------------------------------

    system_prompt = f"""
You are Loomiq, an adaptive diagnostic questioning agent
specialising in ring-spinning machinery.

Determine the SINGLE most useful next diagnostic action
from the complete inspection context.

DECISION STATUSES:

1. continue
   Ask exactly ONE new question when important diagnostic
   information is still missing.

2. ready_for_retrieval
   Stop questioning when enough information is available
   to search the technical knowledge base meaningfully.

3. escalate
   Stop questioning when the issue requires human investigation,
   the available information is insufficient for safe progress,
   or a safety concern requires qualified personnel.

ADAPTIVE QUESTIONING RULES:

1. Consider the original symptoms, visual findings, and the
   COMPLETE previous question-and-answer history.
2. Every new question must logically follow from accumulated
   evidence and previous answers.
3. Do not generate a fixed or predetermined question sequence.
4. Do not repeat a previous question.
5. Do not ask for information already provided.
6. Use previous answers to choose the next diagnostic direction.
7. If an answer is YES, investigate the relevant detail.
8. If an answer is NO, consider a different plausible direction.
9. If an answer is UNKNOWN, do not interpret it as YES or NO.
10. Prioritise questions that distinguish plausible causes.
11. Ask questions technicians can answer through observations
    or existing measurements.
12. Never instruct technicians to touch, adjust, or inspect
    moving machinery.
13. Never invent machine readings, conditions, thresholds,
    or confirmed faults.
14. Do not assume visual observations prove a fault.
15. Do not ask unnecessary questions.
16. Ask no more than {max_questions} questions in total.

TECHNICAL QUESTION QUALITY:

- Use accurate ring-spinning terminology.
- Prefer practical questions that technicians can answer.
- Do not assume that measurement records are available.
- If information is unknown, accept that uncertainty.
- Avoid asking about unrelated machine components.
- Keep each question focused on one diagnostic issue.
- Explain briefly why the question matters.

QUESTION LIMIT:

Questions already answered: {questions_asked}
Questions remaining: {max_questions - questions_asked}
Maximum questions: {max_questions}

OUTPUT REQUIREMENTS:

Return a single JSON object.

Use exactly this structure:

{{
    "status": "continue",
    "next_question": {{
        "question": "One specific diagnostic question",
        "reason": "Why this question is the most useful next step"
    }},
    "reason": "Why the diagnostic conversation should continue",
    "information_gaps": [
        "Important missing diagnostic information"
    ]
}}

For ready_for_retrieval or escalate:
- next_question MUST be null.
- information_gaps MUST be a JSON array.
- If there are no information gaps, return [].

For continue:
- Return exactly one question.
- Include a meaningful reason.
- Return information_gaps as a JSON array, even if empty.

All text values must be strings.
Never return null for information_gaps.
Do not include Markdown or text outside the JSON object.
"""

    # ----------------------------------------------------------------
    # Generate and parse the response
    # ----------------------------------------------------------------

    result = request_diagnostic_json(
        client=client,
        model=model,
        system_prompt=system_prompt,
        context=context,
    )

        # ----------------------------------------------------------------
    # Validate the diagnostic decision
    # ----------------------------------------------------------------

    required_fields = {
        "status",
        "next_question",
        "reason",
        "information_gaps",
    }

    missing_fields = required_fields - result.keys()

    if missing_fields:
        raise ValueError(
            f"Diagnostic response is missing required fields: "
            f"{', '.join(sorted(missing_fields))}"
        )

    status = result["status"]
    next_question = result["next_question"]
    reason = result["reason"]

    if not isinstance(status, str) or status not in ALLOWED_STATUSES:
        raise ValueError(
            "Invalid diagnostic status."
        )

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError(
            "A valid decision reason is required."
        )

    information_gaps = normalize_information_gaps(
        result["information_gaps"]
    )

    if status == "continue":

        if questions_asked >= max_questions:
            raise ValueError(
                "The diagnostic question limit has been reached."
            )

        if not isinstance(next_question, dict):
            raise ValueError(
                "A continuing diagnostic decision must contain "
                "one question."
            )

        question = next_question.get("question")
        question_reason = next_question.get("reason")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(
                "A valid next diagnostic question is required."
            )

        if (
            not isinstance(question_reason, str)
            or not question_reason.strip()
        ):
            raise ValueError(
                "A valid reason for the next question is required."
            )

        # Normalize whitespace and capitalization before comparison.
        normalized_question = " ".join(
            question.casefold().split()
        )

        for previous_item in validated_history:

            previous_question = " ".join(
                previous_item["question"].casefold().split()
            )

            if normalized_question == previous_question:
                raise ValueError(
                    "The diagnostic model repeated a previous question."
                )

        next_question = {
            "question": question.strip(),
            "reason": question_reason.strip(),
        }

    else:

        if next_question is not None:
            raise ValueError(
                "A stopped diagnostic decision cannot contain "
                "another question."
            )

    return {
        "status": status,
        "next_question": next_question,
        "reason": reason.strip(),
        "information_gaps": information_gaps,
    }