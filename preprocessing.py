"""Shared text preprocessing for both model training and Streamlit inference."""

import re

# Detect full URLs and common bare domain names before punctuation is removed.
_URL_PATTERN = re.compile(
    r"(?:https?://|www\.)\S+|\b(?:[a-z0-9-]+\.)+(?:[a-z]{2,})\b",
    flags=re.IGNORECASE,
)
_NON_ALPHANUMERIC_PATTERN = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Normalize a message while retaining digits and a URL marker token.

    URLs are represented by the neutral token ``urltoken``. This records the
    presence of a URL; it does not prove that the URL is malicious.
    """
    normalized = str(text).lower()
    normalized = _URL_PATTERN.sub(" urltoken ", normalized)
    normalized = _NON_ALPHANUMERIC_PATTERN.sub(" ", normalized)
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized
