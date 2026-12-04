"""Reusable TF-IDF feature extraction fitted strictly on training ticket text."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.data.preprocessing import clean_ticket_text

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "vectorizers" / "tfidf_vectorizer.joblib"

TFIDF_CONFIG: dict[str, Any] = {
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_features": 20000,
    "sublinear_tf": True,
}


def build_tfidf_vectorizer(
    ngram_range: tuple[int, int] = TFIDF_CONFIG["ngram_range"],
    min_df: int = TFIDF_CONFIG["min_df"],
    max_features: int = TFIDF_CONFIG["max_features"],
    sublinear_tf: bool = TFIDF_CONFIG["sublinear_tf"],
) -> TfidfVectorizer:
    """Create an unfitted TfidfVectorizer configured with conservative preprocessing."""
    return TfidfVectorizer(
        preprocessor=clean_ticket_text,
        lowercase=False,
        ngram_range=ngram_range,
        min_df=min_df,
        max_features=max_features,
        sublinear_tf=sublinear_tf,
    )


def fit_tfidf_vectorizer(
    train_texts: pd.Series | Sequence[str],
    vectorizer: TfidfVectorizer | None = None,
) -> TfidfVectorizer:
    """Fit a TfidfVectorizer exclusively on training ticket texts."""
    vec = vectorizer if vectorizer is not None else build_tfidf_vectorizer()
    texts = train_texts.tolist() if isinstance(train_texts, pd.Series) else list(train_texts)
    if not texts:
        raise ValueError("Cannot fit TfidfVectorizer on empty training texts.")
    vec.fit(texts)
    return vec


def transform_texts(
    vectorizer: TfidfVectorizer,
    texts: pd.Series | Sequence[str],
) -> csr_matrix:
    """Transform ticket texts using an already-fitted TfidfVectorizer."""
    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("TfidfVectorizer must be fitted before calling transform_texts.")
    text_list = texts.tolist() if isinstance(texts, pd.Series) else list(texts)
    matrix = vectorizer.transform(text_list)
    if matrix.data.size > 0 and not np.all(np.isfinite(matrix.data)):
        raise ValueError("Transformed TF-IDF matrix contains NaN or infinite values.")
    return matrix


def extract_split_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "ticket_text",
) -> tuple[TfidfVectorizer, csr_matrix, csr_matrix, csr_matrix]:
    """Fit TF-IDF on train_df[text_col] only and transform train/validation/test.

    Excludes ticket_id, department, and all target columns from the text matrix.
    """
    for name, frame in (("train", train_df), ("validation", val_df), ("test", test_df)):
        if text_col not in frame.columns:
            raise ValueError(f"Column '{text_col}' not found in {name} DataFrame.")

    vectorizer = fit_tfidf_vectorizer(train_df[text_col])
    x_train = transform_texts(vectorizer, train_df[text_col])
    x_val = transform_texts(vectorizer, val_df[text_col])
    x_test = transform_texts(vectorizer, test_df[text_col])
    return vectorizer, x_train, x_val, x_test


def save_vectorizer(
    vectorizer: TfidfVectorizer,
    output_path: str | Path = DEFAULT_VECTORIZER_PATH,
) -> Path:
    """Persist a fitted TfidfVectorizer to disk using joblib."""
    if not hasattr(vectorizer, "vocabulary_"):
        raise ValueError("Cannot save an unfitted TfidfVectorizer.")
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, path)
    return path


def load_vectorizer(
    input_path: str | Path = DEFAULT_VECTORIZER_PATH,
) -> TfidfVectorizer:
    """Load a persisted TfidfVectorizer from disk using joblib."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Vectorizer file not found: {path}")
    return joblib.load(path)
