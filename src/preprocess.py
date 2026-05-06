import re


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "near",
    "of",
    "on",
    "our",
    "the",
    "this",
    "to",
    "very",
    "with",
}


def normalize_text(text: str) -> str:
    """Lowercase and remove URLs, punctuation, and extra spaces."""
    text = str(text).lower().strip()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text: str) -> list[str]:
    """Split normalized text into lightweight tokens."""
    return [token for token in normalize_text(text).split() if token and token not in STOPWORDS]


def preprocess_text(text: str) -> str:
    """Return a stopword-filtered version of the input text."""
    return " ".join(tokenize(text))
