"""Automated tests for src.data.validation using temporary datasets."""

from __future__ import annotations

import pandas as pd

from src.data.validation import validate_dataset


def _make_valid_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticket_id": "TKT-00001",
                "ticket_text": "Payment failed at checkout.",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Finance",
            },
            {
                "ticket_id": "TKT-00002",
                "ticket_text": "API returns 502 error.",
                "intent": "Technical",
                "sentiment": "Neutral",
                "priority": "Critical",
                "department": "Technical Support",
            },
            {
                "ticket_id": "TKT-00003",
                "ticket_text": "How do I update my recovery email?",
                "intent": "Account",
                "sentiment": "Positive",
                "priority": "Low",
                "department": "Account Support",
            },
        ]
    )


def test_validate_dataset_valid_passes() -> None:
    df = _make_valid_df()
    report = validate_dataset(df, expected_rows=3)

    assert report.passed is True
    assert report.issues == []
    assert report.dimensions["rows"] == 3
    assert report.dimensions["columns"] == 6
    assert report.duplicates["duplicate_rows"] == 0
    assert report.duplicates["duplicate_ticket_ids"] == 0
    assert report.department_intent_consistency["is_consistent"] is True
    assert report.text_length_stats["char_length"]["count"] == 3


def test_validate_dataset_detects_missing_and_whitespace_without_mutating() -> None:
    df = _make_valid_df()
    df.loc[1, "ticket_text"] = "   "
    df.loc[2, "sentiment"] = None
    original_len = len(df)

    report = validate_dataset(df, expected_rows=3)

    assert report.passed is False
    assert report.whitespace_only_values["ticket_text"] == 1
    assert report.missing_values["sentiment"] == 1
    assert len(df) == original_len


def test_validate_dataset_detects_duplicates() -> None:
    df = _make_valid_df()
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)

    report = validate_dataset(df, expected_rows=4)

    assert report.passed is False
    assert report.duplicates["duplicate_rows"] == 1
    assert report.duplicates["duplicate_ticket_ids"] == 1
    assert report.duplicates["duplicate_ticket_texts"] == 1


def test_validate_dataset_detects_invalid_target_labels() -> None:
    df = _make_valid_df()
    df.loc[0, "priority"] = "UnknownPriority"

    report = validate_dataset(
        df,
        expected_rows=3,
        allowed_labels={"priority": ["Low", "Medium", "High", "Critical"]},
    )

    assert report.passed is False
    assert report.target_labels["priority"]["invalid_labels"] == ["UnknownPriority"]


def test_validate_dataset_detects_department_intent_inconsistency() -> None:
    df = _make_valid_df()
    # Map Billing to Technical Support instead of Finance
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                [
                    {
                        "ticket_id": "TKT-00004",
                        "ticket_text": "Billing question routed to tech.",
                        "intent": "Billing",
                        "sentiment": "Neutral",
                        "priority": "Low",
                        "department": "Technical Support",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    report = validate_dataset(df, expected_rows=4)

    assert report.passed is False
    assert report.department_intent_consistency["is_consistent"] is False
    assert "Billing" in report.department_intent_consistency["ambiguous_intents"]
