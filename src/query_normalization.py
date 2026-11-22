import re


# Conservative corrections for common spelling mistakes in user queries.
# Unknown words and technical terminology are deliberately left unchanged.
QUERY_CORRECTIONS = {
    "yran": "yarn",
    "spining": "spinning",
    "spinnning": "spinning",
    "amchine": "machine",
    "amchines": "machines",
    "acccessive": "excessive",
    "acessive": "excessive",
    "excesssive": "excessive",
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
