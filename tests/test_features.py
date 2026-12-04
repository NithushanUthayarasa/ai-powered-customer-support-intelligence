"""Unit tests for Stage 5 TF-IDF feature extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loader import compute_sha256
from src.features.tfidf import (
    TFIDF_CONFIG,
    build_tfidf_vectorizer,
    extract_split_features,
    fit_tfidf_vectorizer,
    load_vectorizer,
    save_vectorizer,
    transform_texts,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_split_dfs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = pd.DataFrame(
        [
            {
                "ticket_id": "TKT-00001",
                "ticket_text": "Payment cannot complete due to gateway timeout!",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Finance",
            },
            {
                "ticket_id": "TKT-00002",
                "ticket_text": "Payment gateway timeout occurred again today!",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Finance",
            },
            {
                "ticket_id": "TKT-00003",
                "ticket_text": "Cannot reset account password on login page.",
                "intent": "Account",
                "sentiment": "Neutral",
                "priority": "Medium",
                "department": "Account Support",
            },
            {
                "ticket_id": "TKT-00004",
                "ticket_text": "Account password reset link is not working.",
                "intent": "Account",
                "sentiment": "Negative",
                "priority": "Medium",
                "department": "Account Support",
            },
        ]
    )
    val_df = pd.DataFrame(
        [
            {
                "ticket_id": "TKT-90001",
                "ticket_text": "BrandNewUnseenToken payment gateway timeout!",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Finance",
            }
        ]
    )
    test_df = pd.DataFrame(
        [
            {
                "ticket_id": "TKT-90002",
                "ticket_text": "AnotherUnseenTestToken account password reset.",
                "intent": "Account",
                "sentiment": "Neutral",
                "priority": "Low",
                "department": "Account Support",
            }
        ]
    )
    return train_df, val_df, test_df


def test_tfidf_default_config_matches_requirements() -> None:
    vec = build_tfidf_vectorizer()
    assert vec.ngram_range == (1, 2)
    assert vec.min_df == 2
    assert vec.max_features == 20000
    assert vec.sublinear_tf is True
    assert TFIDF_CONFIG["ngram_range"] == (1, 2)


def test_vectorizer_fitted_only_on_train_and_ignores_val_test_vocab() -> None:
    train_df, val_df, test_df = _make_split_dfs()
    vectorizer, x_train, x_val, x_test = extract_split_features(train_df, val_df, test_df)

    vocab_before = dict(vectorizer.vocabulary_)
    idf_before = vectorizer.idf_.copy()

    # Unseen tokens from validation/test and ticket_id/department must NOT be in vocabulary
    assert "brandnewunseentoken" not in vocab_before
    assert "anotherunseentesttoken" not in vocab_before
    assert "tkt-00001" not in vocab_before
    assert "finance" not in vocab_before

    # Negations from training text must be preserved
    assert "cannot" in vocab_before

    # Re-transforming validation/test does not mutate vocabulary or IDF weights
    _ = transform_texts(vectorizer, val_df["ticket_text"])
    _ = transform_texts(vectorizer, test_df["ticket_text"])
    assert vectorizer.vocabulary_ == vocab_before
    assert np.allclose(vectorizer.idf_, idf_before)

    # Expected row counts and finite values
    assert x_train.shape[0] == len(train_df)
    assert x_val.shape[0] == len(val_df)
    assert x_test.shape[0] == len(test_df)
    assert x_train.shape[1] == x_val.shape[1] == x_test.shape[1]
    assert np.all(np.isfinite(x_train.data))
    assert np.all(np.isfinite(x_val.data))
    assert np.all(np.isfinite(x_test.data))


def test_save_and_load_vectorizer_roundtrip(tmp_path: Path) -> None:
    train_df, val_df, _ = _make_split_dfs()
    vec = fit_tfidf_vectorizer(train_df["ticket_text"])
    x_val_orig = transform_texts(vec, val_df["ticket_text"])

    artifact = save_vectorizer(vec, tmp_path / "tfidf_vectorizer.joblib")
    loaded = load_vectorizer(artifact)
    x_val_loaded = transform_texts(loaded, val_df["ticket_text"])

    assert loaded.vocabulary_ == vec.vocabulary_
    assert np.allclose(loaded.idf_, vec.idf_)
    assert np.allclose(x_val_orig.toarray(), x_val_loaded.toarray())


def test_unfitted_or_missing_vectorizer_raises() -> None:
    unfitted = build_tfidf_vectorizer()
    with pytest.raises(ValueError, match="must be fitted"):
        transform_texts(unfitted, ["sample text"])

    with pytest.raises(FileNotFoundError):
        load_vectorizer(Path("non_existent_vectorizer.joblib"))


def test_raw_and_split_files_remain_unchanged() -> None:
    paths = [
        PROJECT_ROOT / "data" / "raw" / "synthetic_support_tickets_v5.csv",
        PROJECT_ROOT / "data" / "processed" / "train.csv",
        PROJECT_ROOT / "data" / "processed" / "validation.csv",
        PROJECT_ROOT / "data" / "processed" / "test.csv",
    ]
    hashes = {p.name: compute_sha256(p) for p in paths}
    assert hashes["synthetic_support_tickets_v5.csv"] == "446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA"
    assert hashes["train.csv"] == "5A487F1C67D9C5F36DDC338778DB07ECF99B97E024A921A4F17FE13A49055006"
    assert hashes["validation.csv"] == "CFA051D170A6B5B0593CECD90C0BECA4E6D94FE9AD4C32A2BBFF1BBEB7E4650B"
    assert hashes["test.csv"] == "29E92C6951703E5E2CC737314B8322BE5CBB7D61225454E04072E9B3A62919FB"
