"""Unit tests for Stage 4 conservative text preprocessing and target encodings."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import compute_sha256, load_dataset
from src.data.preprocessing import (
    INTENT_TO_DEPARTMENT,
    INTENT_TO_ID,
    PRIORITY_TO_ID,
    SENTIMENT_TO_ID,
    clean_ticket_text,
    decode_target,
    encode_target,
    encode_targets,
    map_intent_to_department,
    preprocess_texts,
    verify_intent_department_mapping,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_clean_ticket_text_preserves_negations_punctuation_and_urgency() -> None:
    raw = "Hi team—cannot reach 502 Bad Gateway!   We do not have access, never happened before. Need ASAP?"
    cleaned = clean_ticket_text(raw)

    assert "cannot" in cleaned
    assert "not" in cleaned
    assert "never" in cleaned
    assert "502" in cleaned
    assert "asap" in cleaned
    assert "!" in cleaned
    assert "?" in cleaned
    assert "team cannot" in cleaned
    assert "  " not in cleaned


def test_clean_ticket_text_rejects_non_string() -> None:
    with pytest.raises(TypeError, match="Expected ticket_text to be str"):
        clean_ticket_text(None)  # type: ignore[arg-type]


def test_preprocess_texts_does_not_mutate_input() -> None:
    original = pd.Series(["  NOT working!  ", "Cannot   login?"])
    snapshot = original.copy()

    processed = preprocess_texts(original)

    assert original.equals(snapshot)
    assert processed.tolist() == ["not working!", "cannot login?"]


@pytest.mark.parametrize(
    ("target_name", "mapping"),
    [
        ("intent", INTENT_TO_ID),
        ("sentiment", SENTIMENT_TO_ID),
        ("priority", PRIORITY_TO_ID),
    ],
)
def test_target_encoding_is_deterministic_and_reversible(
    target_name: str,
    mapping: dict[str, int],
) -> None:
    labels = pd.Series(list(mapping.keys()))
    encoded = encode_target(labels, target_name)
    decoded = decode_target(encoded, target_name)

    assert encoded.tolist() == [mapping[lbl] for lbl in labels]
    assert decoded.tolist() == labels.tolist()


def test_encode_targets_preserves_original_columns() -> None:
    df = pd.DataFrame(
        [
            {
                "ticket_id": "TKT-00001",
                "ticket_text": "Payment not processed!",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Finance",
            }
        ]
    )
    encoded_df = encode_targets(df)

    assert "intent" in encoded_df.columns
    assert "sentiment" in encoded_df.columns
    assert "priority" in encoded_df.columns
    assert encoded_df.loc[0, "intent"] == "Billing"
    assert encoded_df.loc[0, "intent_id"] == INTENT_TO_ID["Billing"]
    assert encoded_df.loc[0, "sentiment_id"] == SENTIMENT_TO_ID["Negative"]
    assert encoded_df.loc[0, "priority_id"] == PRIORITY_TO_ID["High"]
    assert "intent_id" not in df.columns


def test_unknown_labels_and_ids_raise_value_error() -> None:
    with pytest.raises(ValueError, match="Unknown label"):
        encode_target(["Billing", "UnknownIntent"], "intent")

    with pytest.raises(ValueError, match="missing values"):
        encode_target(pd.Series(["Low", None]), "priority")

    with pytest.raises(ValueError, match="Unknown ID"):
        decode_target([0, 99], "sentiment")

    with pytest.raises(ValueError, match="Unsupported target"):
        encode_target(["Finance"], "department")


def test_intent_to_department_mapping_and_unknown_handling() -> None:
    for intent, dept in INTENT_TO_DEPARTMENT.items():
        assert map_intent_to_department(intent) == dept

    mapped = map_intent_to_department(pd.Series(["Technical", "Billing"]))
    assert mapped.tolist() == ["Technical Support", "Finance"]

    with pytest.raises(ValueError, match="Unknown intent"):
        map_intent_to_department("NonExistentIntent")


def test_processed_splits_conform_to_mappings_and_remain_unchanged() -> None:
    split_paths = [
        PROJECT_ROOT / "data" / "processed" / "train.csv",
        PROJECT_ROOT / "data" / "processed" / "validation.csv",
        PROJECT_ROOT / "data" / "processed" / "test.csv",
    ]
    hashes_before = [compute_sha256(p) for p in split_paths]

    for path in split_paths:
        df = load_dataset(path)
        assert verify_intent_department_mapping(df) is True
        encoded = encode_targets(df)
        assert decode_target(encoded["intent_id"], "intent").tolist() == df["intent"].tolist()
        assert decode_target(encoded["sentiment_id"], "sentiment").tolist() == df["sentiment"].tolist()
        assert decode_target(encoded["priority_id"], "priority").tolist() == df["priority"].tolist()

    hashes_after = [compute_sha256(p) for p in split_paths]
    assert hashes_before == hashes_after
