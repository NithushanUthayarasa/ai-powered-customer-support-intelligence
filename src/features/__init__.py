"""Feature extraction utilities for Stage 5."""

from src.features.tfidf import (
    DEFAULT_VECTORIZER_PATH,
    TFIDF_CONFIG,
    build_tfidf_vectorizer,
    extract_split_features,
    fit_tfidf_vectorizer,
    load_vectorizer,
    save_vectorizer,
    transform_texts,
)

__all__ = [
    "DEFAULT_VECTORIZER_PATH",
    "TFIDF_CONFIG",
    "build_tfidf_vectorizer",
    "extract_split_features",
    "fit_tfidf_vectorizer",
    "load_vectorizer",
    "save_vectorizer",
    "transform_texts",
]
