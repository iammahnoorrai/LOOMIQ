import re


# Conservative corrections for common spelling mistakes in user queries.
# Unknown words and technical terminology are deliberately left unchanged.
QUERY_CORRECTIONS = {
    # Existing corrections
    "yran": "yarn",
    "spining": "spinning",
    "spinnning": "spinning",
    "amchine": "machine",
    "amchines": "machines",
    "acccessive": "excessive",
    "acessive": "excessive",
    "excesssive": "excessive",
    "axcesive": "excessive",
    "brakage": "breakage",
    "brakages": "breakages",
    "breakge": "breakage",
    "excessiv": "excessive",

    # Additional common corrections
    "viberation": "vibration",
    "vibraton": "vibration",
    "vibratoin": "vibration",
    "excesive": "excessive",
    "frequnt": "frequent",
    "frequantly": "frequently",
    "brocken": "broken",
    "looss": "loose",
    "loosenesss": "looseness",
    "noisey": "noisy",
    "abnormaly": "abnormally",
    "maintainance": "maintenance",
    "lubricaton": "lubrication",
    "bearng": "bearing",
    "bearigns": "bearings",
    "spindel": "spindle",
    "spindels": "spindles",
    "traveler": "traveller",
    "travlers": "travellers",
}


def normalize_query(query):
    """
    Correct known spelling mistakes without rewriting unknown terminology.

    The original query should be retained separately for display.
    """
    if not isinstance(query, str):
        return ""

    normalized = query.strip()

    if not normalized:
        return ""

    def replace_word(match):
        word = match.group(0)
        correction = QUERY_CORRECTIONS.get(word.casefold())

        if correction is None:
            return word

        return correction

    return re.sub(
        r"\b[\w]+\b",
        replace_word,
        normalized,
        flags=re.UNICODE,
    )
