from __future__ import annotations

from collections import Counter

import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import TfidfVectorizer

from src.preprocess import normalize_text, preprocess_text


CATEGORY_KEYWORDS = {
    "Sanitation": {"garbage", "waste", "dirty", "drainage", "drain", "sewage", "sweeping", "overflow"},
    "Roads": {"potholes", "road", "repair", "dust", "divider", "construction"},
    "Water Supply": {"water", "pipeline", "leakage", "tanks"},
    "Electricity": {"power", "electricity", "lights", "street", "light", "cuts"},
    "Traffic": {"traffic", "signal", "parking", "vehicles", "bus", "metro"},
    "Public Safety": {"unsafe", "safety", "cctv", "stray", "dogs", "emergency", "accidents"},
    "Governance": {"portal", "status", "officer", "responds", "dashboard", "complaint", "grievance"},
    "Parks & Public Spaces": {"park", "benches", "green", "space", "plants"},
}

POSITIVE_WORDS = {
    "appreciate",
    "cleaner",
    "improved",
    "good",
    "safely",
    "new",
}

NEGATIVE_WORDS = {
    "unbearable",
    "unsafe",
    "struggling",
    "huge",
    "broken",
    "dirty",
    "blocked",
    "faulty",
    "serious",
    "slow",
    "emergency",
    "immediate",
    "dangerously",
    "overflowing",
    "frequent",
    "disturbing",
}

URGENT_WORDS = {
    "emergency",
    "immediate",
    "unsafe",
    "accidents",
    "serious",
    "overflowing",
    "faulty",
    "dangerously",
}


def infer_category(text: str) -> str:
    """Assign the best matching civic service category from keyword overlap."""
    words = set(preprocess_text(text).split())
    category_scores = {
        category: len(words & keywords) for category, keywords in CATEGORY_KEYWORDS.items()
    }
    best_category, best_score = max(category_scores.items(), key=lambda item: item[1])
    return best_category if best_score > 0 else "Other"


def sentiment_score(text: str) -> int:
    """Score sentiment with a simple positive-negative lexicon difference."""
    words = set(preprocess_text(text).split())
    return len(words & POSITIVE_WORDS) - len(words & NEGATIVE_WORDS)


def sentiment_label(score: int) -> str:
    if score > 0:
        return "Positive"
    if score < 0:
        return "Negative"
    return "Neutral"


def urgency_score(text: str) -> int:
    """Estimate urgency on a 1-5 scale using severe complaint signals."""
    words = set(preprocess_text(text).split())
    score = 1
    score += min(len(words & URGENT_WORDS), 3)
    if "not working" in normalize_text(text) or "no officer" in normalize_text(text):
        score += 1
    return min(score, 5)


def extract_topics(texts: list[str], n_topics: int = 4) -> list[str]:
    """Return lightweight topic labels inferred from NMF components."""
    cleaned = [preprocess_text(text) for text in texts if preprocess_text(text)]
    if len(cleaned) < 4:
        return ["general civic feedback"] * len(texts)

    vectorizer = TfidfVectorizer(max_features=200, ngram_range=(1, 2))
    matrix = vectorizer.fit_transform(cleaned)
    topic_count = max(2, min(n_topics, matrix.shape[0] - 1, matrix.shape[1] - 1))
    model = NMF(n_components=topic_count, random_state=42, init="nndsvda", max_iter=300)
    topic_matrix = model.fit_transform(matrix)
    feature_names = vectorizer.get_feature_names_out()

    topic_names = []
    for component in model.components_:
        top_terms = [feature_names[index] for index in component.argsort()[-3:]][::-1]
        topic_names.append(", ".join(top_terms))

    row_topics = topic_matrix.argmax(axis=1)
    assigned_topics = [topic_names[index] for index in row_topics]

    full_topics = []
    cleaned_index = 0
    for text in texts:
        if preprocess_text(text):
            full_topics.append(assigned_topics[cleaned_index])
            cleaned_index += 1
        else:
            full_topics.append("general civic feedback")
    return full_topics


def analyze_feedback(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Run the full baseline NLP pipeline on public feedback data."""
    df = dataframe.copy()
    df["clean_text"] = df["feedback_text"].apply(preprocess_text)
    df["category"] = df["feedback_text"].apply(infer_category)
    df["sentiment_score"] = df["feedback_text"].apply(sentiment_score)
    df["sentiment"] = df["sentiment_score"].apply(sentiment_label)
    df["urgency"] = df["feedback_text"].apply(urgency_score)
    df["topic"] = extract_topics(df["feedback_text"].tolist())
    return df


def summarize_dataframe(df: pd.DataFrame) -> dict[str, object]:
    """Create summary metrics for dashboards and reports."""
    most_common_category = Counter(df["category"]).most_common(1)[0][0]
    highest_urgency = df.sort_values("urgency", ascending=False).head(5)[
        ["feedback_id", "ward", "category", "urgency", "feedback_text"]
    ]
    ward_breakdown = (
        df.groupby(["ward", "category"]).size().reset_index(name="count").sort_values(["ward", "count"], ascending=[True, False])
    )
    return {
        "total_feedback": int(len(df)),
        "most_common_category": most_common_category,
        "negative_feedback_count": int((df["sentiment"] == "Negative").sum()),
        "average_urgency": round(float(df["urgency"].mean()), 2),
        "top_urgent_issues": highest_urgency,
        "ward_breakdown": ward_breakdown,
    }
