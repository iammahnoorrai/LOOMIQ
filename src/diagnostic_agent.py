import json

MAX_DIAGNOSTIC_QUESTIONS = 3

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

    Each decision uses the complete diagnostic conversation.
    """

    if not isinstance(symptoms, str) or not symptoms.strip():
        raise ValueError("Symptoms are required.")

    if not isinstance(visual_analysis, dict):
        raise ValueError("Visual analysis must be a dictionary.")

    if not 1 <= max_questions <= MAX_DIAGNOSTIC_QUESTIONS:
        raise ValueError("Maximum questions must be between 1 and 3.")

    if conversation_history is None:
        conversation_history = []

    if not isinstance(conversation_history, list):
        raise ValueError("Conversation history must be a list.")

    # Validate the conversation history.
    validated_history = []

    for item in conversation_history:
        if not isinstance(item, dict):
            raise ValueError("Invalid conversation history item.")

        question = item.get("question")
        answer = item.get("answer")

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(answer, str)
            or not answer.strip()
        ):
            raise ValueError("Each conversation item needs a question and answer.")

        validated_history.append({
            "question": question.strip(),
            "answer": answer.strip(),
        })

    questions_asked = len(validated_history)

    if questions_asked > max_questions:
        raise ValueError("Question limit has already been exceeded.")

    # Never ask beyond the configured limit.
    if questions_asked >= max_questions:
        return {
            "status": "ready_for_retrieval",
            "next_question": None,
            "reason": "The maximum number of diagnostic questions has been reached.",
            "information_gaps": [],
        }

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

    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "system",
                "content": f"""
You are Loomiq, an adaptive diagnostic questioning agent
specialising in ring-spinning machinery.

Your task is to determine the SINGLE most useful next
diagnostic action from the complete inspection context.

You are conducting a sequential diagnostic conversation.
You must adapt each new question to the technician's
previous answers.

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
2. Every new question must logically follow from the accumulated
   evidence and previous answers.
3. Do not generate a fixed list or predetermined question sequence.
4. Do not repeat a previous question or ask for information
   already provided.
5. Use answers to choose the next diagnostic direction.
6. If an answer is YES, investigate the relevant detail.
   For example, if overheating is confirmed, ask for the
   recorded temperature and measurement location.
7. If an answer is NO, investigate a different plausible
   diagnostic direction.
8. If an answer is UNKNOWN, do not interpret it as YES or NO.
   Ask for an observable detail only if it is useful.
9. Prioritise questions that distinguish plausible causes.
10. Ask clear questions that technicians can answer using
    observations or existing measurements.
11. Never instruct technicians to touch, adjust, or inspect
    moving machinery.
12. Never invent machine readings, component conditions,
    diagnostic thresholds, or confirmed faults.
13. Do not assume that visual observations prove a fault.
14. Do not ask unnecessary questions when the available
    information is sufficient for evidence retrieval.
15. You may ask no more than {max_questions} questions in total.

QUESTION LIMIT:

The inspection has already asked {questions_asked} questions.
There are {max_questions - questions_asked} questions remaining.

If no further question is needed, return ready_for_retrieval.
If the maximum has been reached, do not return another question.

Return valid JSON only, using this structure:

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

For ready_for_retrieval or escalate, next_question must be null.

All text values must be strings.
information_gaps must be a list of strings.
Return exactly one question when status is continue.
"""
            },
            {
                "role": "user",
                "content": json.dumps(context),
            },
        ],
        # response_format={"type": "json_object"},
        max_completion_tokens=700,
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("LLM returned an empty diagnostic response.")

    result = json.loads(content)

    if not isinstance(result, dict):
        raise ValueError("Diagnostic response must be a JSON object.")

    status = result.get("status")
    next_question = result.get("next_question")
    reason = result.get("reason")
    information_gaps = result.get("information_gaps")

    if status not in {
        "continue",
        "ready_for_retrieval",
        "escalate",
    }:
        raise ValueError("Invalid diagnostic status.")

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("A valid decision reason is required.")

    if not isinstance(information_gaps, list) or not all(
        isinstance(gap, str) for gap in information_gaps
    ):
        raise ValueError("Invalid information gaps.")

    if status == "continue":
        if questions_asked >= max_questions:
            raise ValueError("The agent exceeded the question limit.")

        if not isinstance(next_question, dict):
            raise ValueError("The next question is missing.")

        question = next_question.get("question")
        question_reason = next_question.get("reason")

        if (
            not isinstance(question, str)
            or not question.strip()
            or not isinstance(question_reason, str)
            or not question_reason.strip()
        ):
            raise ValueError("The next question or its reason is invalid.")

        # Prevent accidental repetition.
        previous_questions = {
            item["question"].casefold()
            for item in validated_history
        }

        if question.strip().casefold() in previous_questions:
            raise ValueError("The agent repeated a previous question.")

        next_question = {
            "question": question.strip(),
            "reason": question_reason.strip(),
        }

    else:
        if next_question is not None:
            raise ValueError(
                "A stopped diagnostic decision cannot contain another question."
            )

    return {
        "status": status,
        "next_question": next_question,
        "reason": reason.strip(),
        "information_gaps": information_gaps,
    }
