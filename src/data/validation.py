"""Dataset validation checks for Stage 1 without modifying input records."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import pandas as pd

from src.data.loader import EXPECTED_COLUMNS

TARGET_COLUMNS: tuple[str, ...] = ("intent", "sentiment", "priority", "department")


@dataclass
class ValidationReport:
    """Structured result of dataset validation checks."""

    dimensions: dict[str, Any]
    schema: dict[str, Any]
    dtypes: dict[str, str]
    missing_values: dict[str, int]
    whitespace_only_values: dict[str, int]
    duplicates: dict[str, int]
    target_labels: dict[str, Any]
    department_intent_consistency: dict[str, Any]
    class_distributions: dict[str, dict[str, dict[str, float | int]]]
    text_length_stats: dict[str, Any]
    issues: list[str] = field(default_factory=list)
    passed: bool = True

    def to_dict(self) -> dict[str, Any]:
        """Convert the report into a JSON-serializable dictionary."""
        return asdict(self)


def _check_dimensions(df: pd.DataFrame, expected_rows: int | None) -> tuple[dict[str, Any], list[str]]:
    rows, cols = df.shape
    issues: list[str] = []
    matches_expected = expected_rows is None or rows == expected_rows
    if not matches_expected:
        issues.append(f"Expected {expected_rows} rows, found {rows}.")
    if rows == 0:
        issues.append("Dataset contains 0 rows.")
    return {
        "rows": int(rows),
        "columns": int(cols),
        "expected_rows": expected_rows,
        "matches_expected_rows": matches_expected,
    }, issues


def _check_schema(
    df: pd.DataFrame,
    expected_columns: Sequence[str],
) -> tuple[dict[str, Any], list[str]]:
    actual = list(df.columns)
    expected = list(expected_columns)
    missing = [col for col in expected if col not in actual]
    unexpected = [col for col in actual if col not in expected]
    exact_order_match = actual == expected
    issues: list[str] = []
    if missing:
        issues.append(f"Missing expected columns: {missing}")
    if unexpected:
        issues.append(f"Unexpected extra columns: {unexpected}")
    return {
        "actual_columns": actual,
        "expected_columns": expected,
        "missing_columns": missing,
        "unexpected_columns": unexpected,
        "exact_order_match": exact_order_match,
    }, issues


def _check_missing_and_whitespace(df: pd.DataFrame) -> tuple[dict[str, int], dict[str, int], list[str]]:
    missing_counts: dict[str, int] = {}
    whitespace_counts: dict[str, int] = {}
    issues: list[str] = []

    for col in df.columns:
        null_count = int(df[col].isna().sum())
        missing_counts[col] = null_count

        non_null = df[col].dropna()
        if pd.api.types.is_string_dtype(df[col]) or df[col].dtype == object:
            ws_count = int(non_null.astype(str).str.strip().eq("").sum())
        else:
            ws_count = 0
        whitespace_counts[col] = ws_count

        if null_count > 0:
            issues.append(f"Column '{col}' has {null_count} missing values.")
        if ws_count > 0:
            issues.append(f"Column '{col}' has {ws_count} whitespace-only values.")

    return missing_counts, whitespace_counts, issues


def _check_duplicates(df: pd.DataFrame) -> tuple[dict[str, int], list[str]]:
    dup_rows = int(df.duplicated().sum())
    dup_ids = int(df["ticket_id"].duplicated().sum()) if "ticket_id" in df.columns else 0
    dup_texts = int(df["ticket_text"].duplicated().sum()) if "ticket_text" in df.columns else 0
    issues: list[str] = []
    if dup_rows > 0:
        issues.append(f"Found {dup_rows} duplicate rows.")
    if dup_ids > 0:
        issues.append(f"Found {dup_ids} duplicate ticket_id values.")
    return {
        "duplicate_rows": dup_rows,
        "duplicate_ticket_ids": dup_ids,
        "duplicate_ticket_texts": dup_texts,
    }, issues


def _check_target_labels(
    df: pd.DataFrame,
    target_columns: Sequence[str],
    allowed_labels: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, Any], list[str]]:
    results: dict[str, Any] = {}
    issues: list[str] = []

    for col in target_columns:
        if col not in df.columns:
            results[col] = {"present": False, "observed_labels": [], "invalid_labels": []}
            continue

        non_null = df[col].dropna().astype(str)
        observed = sorted(non_null.unique().tolist())
        blank_or_null = int(df[col].isna().sum() + non_null.str.strip().eq("").sum())

        invalid: list[str] = []
        if allowed_labels and col in allowed_labels:
            allowed_set = set(allowed_labels[col])
            invalid = sorted([val for val in observed if val not in allowed_set])
            if invalid:
                issues.append(f"Column '{col}' contains invalid target labels: {invalid}")

        results[col] = {
            "present": True,
            "unique_count": len(observed),
            "observed_labels": observed,
            "invalid_labels": invalid,
            "missing_or_blank_count": blank_or_null,
        }

    return results, issues


def _check_department_intent_consistency(
    df: pd.DataFrame,
    expected_department_to_intent: Mapping[str, Sequence[str]] | None,
) -> tuple[dict[str, Any], list[str]]:
    if "department" not in df.columns or "intent" not in df.columns:
        return {"available": False}, ["Cannot check department-to-intent consistency without both columns."]

    valid_pairs = df[["department", "intent"]].dropna()
    grouped_dept_to_intent = (
        valid_pairs.groupby("department")["intent"]
        .value_counts()
        .unstack(fill_value=0)
    )
    dept_to_intents: dict[str, list[str]] = {
        str(dept): sorted(valid_pairs.loc[valid_pairs["department"] == dept, "intent"].astype(str).unique().tolist())
        for dept in sorted(valid_pairs["department"].astype(str).unique())
    }
    intent_to_depts: dict[str, list[str]] = {
        str(intent): sorted(valid_pairs.loc[valid_pairs["intent"] == intent, "department"].astype(str).unique().tolist())
        for intent in sorted(valid_pairs["intent"].astype(str).unique())
    }

    ambiguous_intents = {
        intent: depts for intent, depts in intent_to_depts.items() if len(depts) > 1
    }

    issues: list[str] = []
    if ambiguous_intents:
        issues.append(
            f"Intents mapped to multiple departments: {ambiguous_intents}"
        )

    unexpected_pairs: list[dict[str, Any]] = []
    if expected_department_to_intent is not None:
        allowed_pairs = {
            (str(dept), str(intent))
            for dept, intents in expected_department_to_intent.items()
            for intent in intents
        }
        pair_counts = valid_pairs.groupby(["department", "intent"]).size()
        for (dept, intent), count in pair_counts.items():
            if (str(dept), str(intent)) not in allowed_pairs:
                unexpected_pairs.append(
                    {"department": str(dept), "intent": str(intent), "count": int(count)}
                )
        if unexpected_pairs:
            issues.append(
                f"Found unexpected department-intent pairs: {unexpected_pairs}"
            )

    crosstab_dict = {
        str(dept): {str(intent): int(cnt) for intent, cnt in row.items() if cnt > 0}
        for dept, row in grouped_dept_to_intent.iterrows()
    }

    return {
        "available": True,
        "department_to_intents": dept_to_intents,
        "intent_to_departments": intent_to_depts,
        "ambiguous_intents": ambiguous_intents,
        "unexpected_pairs": unexpected_pairs,
        "crosstab": crosstab_dict,
        "is_consistent": len(ambiguous_intents) == 0 and len(unexpected_pairs) == 0,
    }, issues


def _compute_class_distributions(
    df: pd.DataFrame,
    target_columns: Sequence[str],
) -> dict[str, dict[str, dict[str, float | int]]]:
    distributions: dict[str, dict[str, dict[str, float | int]]] = {}
    total_rows = len(df)

    for col in target_columns:
        if col not in df.columns:
            continue
        counts = df[col].fillna("<MISSING>").astype(str).value_counts()
        distributions[col] = {
            label: {
                "count": int(count),
                "percentage": round((int(count) / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
            }
            for label, count in counts.items()
        }

    return distributions


def _compute_text_length_stats(df: pd.DataFrame) -> dict[str, Any]:
    if "ticket_text" not in df.columns:
        return {"available": False}

    texts = df["ticket_text"].dropna().astype(str)
    if texts.empty:
        return {"available": True, "non_null_count": 0}

    char_lengths = texts.str.len()
    word_counts = texts.str.split().str.len()

    def _summarize(series: pd.Series) -> dict[str, float | int]:
        return {
            "count": int(series.count()),
            "min": int(series.min()),
            "p25": round(float(series.quantile(0.25)), 2),
            "median": round(float(series.median()), 2),
            "mean": round(float(series.mean()), 2),
            "p75": round(float(series.quantile(0.75)), 2),
            "max": int(series.max()),
            "std": round(float(series.std(ddof=1)), 2) if len(series) > 1 else 0.0,
        }

    return {
        "available": True,
        "char_length": _summarize(char_lengths),
        "word_count": _summarize(word_counts),
    }


def validate_dataset(
    df: pd.DataFrame,
    expected_rows: int | None = 5000,
    expected_columns: Sequence[str] = EXPECTED_COLUMNS,
    target_columns: Sequence[str] = TARGET_COLUMNS,
    allowed_labels: Mapping[str, Sequence[str]] | None = None,
    expected_department_to_intent: Mapping[str, Sequence[str]] | None = None,
) -> ValidationReport:
    """Run all Stage 1 validation checks on a DataFrame without modifying it."""
    issues: list[str] = []

    dimensions, dim_issues = _check_dimensions(df, expected_rows)
    issues.extend(dim_issues)

    schema, schema_issues = _check_schema(df, expected_columns)
    issues.extend(schema_issues)

    dtypes = {str(col): str(dtype) for col, dtype in df.dtypes.items()}

    missing_values, whitespace_only_values, mv_issues = _check_missing_and_whitespace(df)
    issues.extend(mv_issues)

    duplicates, dup_issues = _check_duplicates(df)
    issues.extend(dup_issues)

    target_labels, label_issues = _check_target_labels(df, target_columns, allowed_labels)
    issues.extend(label_issues)

    dept_intent, consistency_issues = _check_department_intent_consistency(
        df, expected_department_to_intent
    )
    issues.extend(consistency_issues)

    class_distributions = _compute_class_distributions(df, target_columns)
    text_length_stats = _compute_text_length_stats(df)

    return ValidationReport(
        dimensions=dimensions,
        schema=schema,
        dtypes=dtypes,
        missing_values=missing_values,
        whitespace_only_values=whitespace_only_values,
        duplicates=duplicates,
        target_labels=target_labels,
        department_intent_consistency=dept_intent,
        class_distributions=class_distributions,
        text_length_stats=text_length_stats,
        issues=issues,
        passed=len(issues) == 0,
    )
