"""Automated tests for src.data.loader using temporary datasets."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data.loader import EXPECTED_COLUMNS, compute_sha256, load_dataset


def _write_sample_csv(path: Path, rows: list[dict[str, str]]) -> Path:
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


def test_load_dataset_success(tmp_path: Path) -> None:
    csv_path = _write_sample_csv(
        tmp_path / "valid_tickets.csv",
        [
            {
                "ticket_id": "TKT-00001",
                "ticket_text": "Cannot reset my password.",
                "intent": "Account",
                "sentiment": "Negative",
                "priority": "High",
                "department": "Account Support",
            },
            {
                "ticket_id": "TKT-00002",
                "ticket_text": "Invoice shows double charge.",
                "intent": "Billing",
                "sentiment": "Negative",
                "priority": "Medium",
                "department": "Finance",
            },
        ],
    )

    df = load_dataset(csv_path)

    assert list(df.columns) == list(EXPECTED_COLUMNS)
    assert len(df) == 2
    assert df.loc[0, "ticket_id"] == "TKT-00001"


def test_load_dataset_missing_file(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError, match="Dataset file not found"):
        load_dataset(missing)


def test_load_dataset_directory_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a regular file"):
        load_dataset(tmp_path)


def test_load_dataset_empty_file(tmp_path: Path) -> None:
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="empty"):
        load_dataset(empty_csv)


def test_load_dataset_missing_required_columns(tmp_path: Path) -> None:
    csv_path = _write_sample_csv(
        tmp_path / "missing_cols.csv",
        [
            {
                "ticket_id": "TKT-00001",
                "ticket_text": "Hello",
                "intent": "General",
            }
        ],
    )

    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(csv_path)


def test_compute_sha256_consistent(tmp_path: Path) -> None:
    sample = tmp_path / "sample.csv"
    sample.write_text("a,b\n1,2\n", encoding="utf-8")

    hash_1 = compute_sha256(sample)
    hash_2 = compute_sha256(sample)

    assert len(hash_1) == 64
    assert hash_1 == hash_2


def test_compute_sha256_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        compute_sha256(tmp_path / "missing.csv")
