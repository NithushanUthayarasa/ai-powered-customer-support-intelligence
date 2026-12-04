"""Automated tests for scripts.create_splits using temporary synthetic datasets."""

from __future__ import annotations

import pandas as pd
import pytest

from scripts.create_splits import (
    build_joint_labels,
    create_joint_stratified_splits,
    verify_splits,
)


def _make_stratifiable_df(copies_per_combo: int = 10) -> pd.DataFrame:
    combos = [
        ("Technical", "Negative", "Critical", "Technical Support"),
        ("Billing", "Neutral", "Medium", "Finance"),
        ("Account", "Positive", "Low", "Account Support"),
        ("Service", "Negative", "High", "Customer Service"),
    ]
    rows = []
    idx = 1
    for _ in range(copies_per_combo):
        for intent, sentiment, priority, dept in combos:
            rows.append(
                {
                    "ticket_id": f"TKT-{idx:05d}",
                    "ticket_text": f"Unique ticket body number {idx} for {intent} {sentiment} {priority}.",
                    "intent": intent,
                    "sentiment": sentiment,
                    "priority": priority,
                    "department": dept,
                }
            )
            idx += 1
    return pd.DataFrame(rows)


def test_create_joint_stratified_splits_success_and_zero_overlap() -> None:
    df = _make_stratifiable_df(copies_per_combo=15)  # 60 rows -> 42 / 9 / 9
    train_df, val_df, test_df = create_joint_stratified_splits(df, seed=42)

    assert len(train_df) == 42
    assert len(val_df) == 9
    assert len(test_df) == 9

    verification = verify_splits(df, train_df, val_df, test_df)
    assert verification["total_source_rows"] == 60
    assert all(v == 0 for v in verification["overlaps"]["ticket_id"].values())
    assert all(v == 0 for v in verification["overlaps"]["exact_text"].values())
    assert all(v == 0 for v in verification["overlaps"]["normalized_text"].values())

    full_joint = set(build_joint_labels(df).unique())
    assert set(build_joint_labels(train_df).unique()) == full_joint
    assert set(build_joint_labels(val_df).unique()) == full_joint
    assert set(build_joint_labels(test_df).unique()) == full_joint


def test_create_joint_stratified_splits_reproducible_seed() -> None:
    df = _make_stratifiable_df(copies_per_combo=15)
    tr1, va1, te1 = create_joint_stratified_splits(df, seed=42)
    tr2, va2, te2 = create_joint_stratified_splits(df, seed=42)

    assert tr1["ticket_id"].tolist() == tr2["ticket_id"].tolist()
    assert va1["ticket_id"].tolist() == va2["ticket_id"].tolist()
    assert te1["ticket_id"].tolist() == te2["ticket_id"].tolist()


def test_create_joint_stratified_splits_fails_on_rare_joint_stratum() -> None:
    df = _make_stratifiable_df(copies_per_combo=10)
    # Add a single-record joint combination that cannot appear in all 3 splits
    rare = pd.DataFrame(
        [
            {
                "ticket_id": "TKT-99999",
                "ticket_text": "Rare unique combination.",
                "intent": "General",
                "sentiment": "Positive",
                "priority": "Critical",
                "department": "General Support",
            }
        ]
    )
    df_with_rare = pd.concat([df, rare], ignore_index=True)

    with pytest.raises(ValueError, match="Cannot preserve all joint"):
        create_joint_stratified_splits(df_with_rare, seed=42)


def test_verify_splits_detects_normalized_text_overlap() -> None:
    df = _make_stratifiable_df(copies_per_combo=10)
    tr, va, te = create_joint_stratified_splits(df, seed=42)

    # Inject case-insensitive duplicate text into validation
    va_bad = va.copy()
    va_bad.loc[0, "ticket_text"] = tr.loc[0, "ticket_text"].upper()

    with pytest.raises(ValueError, match="normalized_text overlap"):
        verify_splits(df, tr, va_bad, te)
