"""Conservative text preprocessing, target label encodings, and intent-to-department mapping."""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Mapping, Sequence, overload

import pandas as pd

INTENT_TO_ID: dict[str, int] = {
    "Account": 0,
    "Billing": 1,
    "General": 2,
    "Service": 3,
    "Technical": 4,
}

SENTIMENT_TO_ID: dict[str, int] = {
    "Negative": 0,
    "Neutral": 1,
    "Positive": 2,
}

PRIORITY_TO_ID: dict[str, int] = {
    "Low": 0,
    "Medium": 1,
    "High": 2,
    "Critical": 3,
}

ID_TO_INTENT: dict[int, str] = {idx: label for label, idx in INTENT_TO_ID.items()}
ID_TO_SENTIMENT: dict[int, str] = {idx: label for label, idx in SENTIMENT_TO_ID.items()}
ID_TO_PRIORITY: dict[int, str] = {idx: label for label, idx in PRIORITY_TO_ID.items()}

TARGET_MAPPINGS: dict[str, dict[str, int]] = {
    "intent": INTENT_TO_ID,
    "sentiment": SENTIMENT_TO_ID,
    "priority": PRIORITY_TO_ID,
}

REVERSE_TARGET_MAPPINGS: dict[str, dict[int, str]] = {
    "intent": ID_TO_INTENT,
    "sentiment": ID_TO_SENTIMENT,
    "priority": ID_TO_PRIORITY,
}

INTENT_TO_DEPARTMENT: dict[str, str] = {
    "Account": "Account Support",
    "Billing": "Finance",
    "General": "General Support",
    "Service": "Customer Service",
    "Technical": "Technical Support",
}

_DASH_PATTERN = re.compile(r"[\u2013\u2014]+")
_WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_ticket_text(text: str, lowercase: bool = True) -> str:
    """Conservatively normalize a single support ticket text.

    Preserves negations ('not', 'never', 'cannot'), meaningful punctuation
    ('!', '?', '.', ','), numbers/error codes ('502', '400'), and urgency terms.
    Separates em/en dashes with spaces so adjacent words do not merge.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected ticket_text to be str, got {type(text).__name__}.")

    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.replace("\u2019", "'").replace("\u2018", "'")
    normalized = normalized.replace("\u201c", '"').replace("\u201d", '"')
    normalized = _DASH_PATTERN.sub(" ", normalized)
    if lowercase:
        normalized = normalized.lower()
    normalized = _WHITESPACE_PATTERN.sub(" ", normalized).strip()
    return normalized


def preprocess_texts(texts: pd.Series | Iterable[str], lowercase: bool = True) -> pd.Series:
    """Apply conservative text normalization to a sequence or Series without mutating input."""
    series = texts if isinstance(texts, pd.Series) else pd.Series(list(texts))
    return series.map(lambda item: clean_ticket_text(item, lowercase=lowercase))


def _get_mapping(target_name: str) -> tuple[Mapping[str, int], Mapping[int, str]]:
    if target_name not in TARGET_MAPPINGS:
        raise ValueError(
            f"Unsupported target '{target_name}'. Expected one of {sorted(TARGET_MAPPINGS.keys())}."
        )
    return TARGET_MAPPINGS[target_name], REVERSE_TARGET_MAPPINGS[target_name]


def encode_target(values: pd.Series | Sequence[str], target_name: str) -> pd.Series:
    """Encode string target labels into deterministic integer IDs.

    Raises:
        ValueError: If target_name is unsupported or any label is missing/unknown.
    """
    forward_map, _ = _get_mapping(target_name)
    series = values if isinstance(values, pd.Series) else pd.Series(list(values))

    if series.isna().any():
        raise ValueError(f"Target '{target_name}' contains missing values and cannot be encoded.")

    str_series = series.astype(str)
    unknown = sorted(set(str_series.unique()) - set(forward_map.keys()))
    if unknown:
        raise ValueError(
            f"Unknown label(s) for target '{target_name}': {unknown}. "
            f"Allowed labels: {sorted(forward_map.keys())}"
        )

    return str_series.map(forward_map).astype("int64")


def decode_target(values: pd.Series | Sequence[int], target_name: str) -> pd.Series:
    """Decode integer target IDs back to original string labels.

    Raises:
        ValueError: If target_name is unsupported or any ID is missing/unknown.
    """
    _, reverse_map = _get_mapping(target_name)
    series = values if isinstance(values, pd.Series) else pd.Series(list(values))

    if series.isna().any():
        raise ValueError(f"Encoded target '{target_name}' contains missing values.")

    try:
        int_series = series.astype("int64")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Encoded target '{target_name}' must contain integer IDs: {exc}") from exc

    unknown = sorted(set(int_series.unique().tolist()) - set(reverse_map.keys()))
    if unknown:
        raise ValueError(
            f"Unknown ID(s) for target '{target_name}': {unknown}. "
            f"Allowed IDs: {sorted(reverse_map.keys())}"
        )

    return int_series.map(reverse_map)


def encode_targets(
    df: pd.DataFrame,
    targets: Sequence[str] = ("intent", "sentiment", "priority"),
    suffix: str = "_id",
) -> pd.DataFrame:
    """Return a copy of df with deterministic integer target columns appended.

    Original string label columns are preserved unchanged.
    """
    result = df.copy()
    for target in targets:
        if target not in result.columns:
            raise ValueError(f"Required target column '{target}' not found in DataFrame.")
        result[f"{target}{suffix}"] = encode_target(result[target], target)
    return result


@overload
def map_intent_to_department(intents: str) -> str: ...


@overload
def map_intent_to_department(intents: pd.Series | Sequence[str]) -> pd.Series: ...


def map_intent_to_department(intents: str | pd.Series | Sequence[str]) -> str | pd.Series:
    """Map intent label(s) deterministically to the corresponding department."""
    if isinstance(intents, str):
        if intents not in INTENT_TO_DEPARTMENT:
            raise ValueError(
                f"Unknown intent '{intents}'. Allowed intents: {sorted(INTENT_TO_DEPARTMENT.keys())}"
            )
        return INTENT_TO_DEPARTMENT[intents]

    series = intents if isinstance(intents, pd.Series) else pd.Series(list(intents))
    if series.isna().any():
        raise ValueError("Intents contain missing values and cannot be mapped to departments.")

    str_series = series.astype(str)
    unknown = sorted(set(str_series.unique()) - set(INTENT_TO_DEPARTMENT.keys()))
    if unknown:
        raise ValueError(
            f"Unknown intent(s) for department mapping: {unknown}. "
            f"Allowed intents: {sorted(INTENT_TO_DEPARTMENT.keys())}"
        )
    return str_series.map(INTENT_TO_DEPARTMENT)


def verify_intent_department_mapping(df: pd.DataFrame) -> bool:
    """Verify that every row in df conforms to the 1-to-1 INTENT_TO_DEPARTMENT mapping."""
    if "intent" not in df.columns or "department" not in df.columns:
        raise ValueError("DataFrame must contain both 'intent' and 'department' columns.")

    expected_departments = map_intent_to_department(df["intent"])
    mismatches = df[df["department"].astype(str) != expected_departments]
    if not mismatches.empty:
        sample = mismatches[["intent", "department"]].drop_duplicates().to_dict("records")
        raise ValueError(f"Found intent-to-department mapping mismatches: {sample}")
    return True
