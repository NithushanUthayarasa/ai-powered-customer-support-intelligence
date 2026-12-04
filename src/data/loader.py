"""Reusable CSV dataset loading utilities."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "raw" / "synthetic_support_tickets_v5.csv"

EXPECTED_COLUMNS: tuple[str, ...] = (
    "ticket_id",
    "ticket_text",
    "intent",
    "sentiment",
    "priority",
    "department",
)


def compute_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Calculate the SHA-256 hex digest of a file without modifying it."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    if not path.is_file():
        raise ValueError(f"Expected a file path for hashing, got: {path}")

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def load_dataset(
    file_path: str | Path | None = None,
    required_columns: Sequence[str] = EXPECTED_COLUMNS,
) -> pd.DataFrame:
    """Load a support-tickets CSV file and validate its existence and schema.

    Args:
        file_path: Path to the CSV file. Defaults to ``DEFAULT_DATASET_PATH``.
        required_columns: Column names that must be present in the CSV.

    Returns:
        Loaded ``pandas.DataFrame`` without modifying the source CSV.

    Raises:
        FileNotFoundError: If ``file_path`` does not exist.
        ValueError: If ``file_path`` is not a file, cannot be parsed, is empty,
            or is missing any required columns.
    """
    path = Path(file_path) if file_path is not None else DEFAULT_DATASET_PATH

    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a regular file: {path}")

    try:
        df = pd.read_csv(path, encoding="utf-8")
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file is empty: {path}") from exc
    except Exception as exc:
        raise ValueError(f"Failed to read CSV dataset '{path}': {exc}") from exc

    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset '{path}' is missing required columns: {missing_columns}. "
            f"Found columns: {list(df.columns)}"
        )

    return df
