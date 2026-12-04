"""Generate a basic dataset profile for synthetic_support_tickets_v5.csv inside reports/."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DEFAULT_DATASET_PATH, compute_sha256, load_dataset
from src.data.validation import TARGET_COLUMNS, validate_dataset


def build_profile_markdown(profile: dict) -> str:
    """Format the dataset profile as a readable Markdown report."""
    lines = [
        "# Dataset Profile Report",
        "",
        f"- **Generated (UTC):** {profile['generated_at_utc']}",
        f"- **Dataset Path:** `{profile['dataset_path']}`",
        f"- **File Size (bytes):** {profile['file_size_bytes']:,}",
        f"- **SHA-256:** `{profile['sha256']}`",
        f"- **Dimensions:** {profile['rows']:,} rows x {profile['columns']} columns",
        "",
        "## Columns & Data Types",
        "",
        "| Column | Dtype | Missing | Whitespace-Only | Unique Values |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for col, info in profile["column_summary"].items():
        lines.append(
            f"| `{col}` | `{info['dtype']}` | {info['missing']} | {info['whitespace_only']} | {info['unique_count']} |"
        )

    lines.extend(["", "## Class Distributions", ""])
    for col, dist in profile["class_distributions"].items():
        lines.append(f"### `{col}`")
        lines.append("")
        lines.append("| Label | Count | Percentage |")
        lines.append("| --- | ---: | ---: |")
        for label, stats in dist.items():
            lines.append(f"| `{label}` | {stats['count']:,} | {stats['percentage']:.2f}% |")
        lines.append("")

    text_stats = profile["text_length_stats"]
    if text_stats.get("available"):
        lines.extend(
            [
                "## Ticket Text Length Statistics",
                "",
                "| Metric | Min | P25 | Median | Mean | P75 | Max | Std |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for metric_key, label in (("char_length", "Characters"), ("word_count", "Words")):
            s = text_stats[metric_key]
            lines.append(
                f"| {label} | {s['min']} | {s['p25']} | {s['median']} | {s['mean']} | {s['p75']} | {s['max']} | {s['std']} |"
            )
        lines.append("")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect support tickets dataset and save profile to reports/.")
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to input CSV dataset.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=PROJECT_ROOT / "reports",
        help="Directory to write generated reports.",
    )
    args = parser.parse_args()

    dataset_path = args.input.resolve()
    reports_dir = args.reports_dir.resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(dataset_path)
    report = validate_dataset(df, expected_rows=None)

    column_summary = {}
    for col in df.columns:
        column_summary[col] = {
            "dtype": report.dtypes[col],
            "missing": report.missing_values[col],
            "whitespace_only": report.whitespace_only_values[col],
            "unique_count": int(df[col].nunique(dropna=True)),
        }

    profile = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)) if dataset_path.is_relative_to(PROJECT_ROOT) else str(dataset_path),
        "file_size_bytes": dataset_path.stat().st_size,
        "sha256": compute_sha256(dataset_path),
        "rows": report.dimensions["rows"],
        "columns": report.dimensions["columns"],
        "column_summary": column_summary,
        "class_distributions": report.class_distributions,
        "text_length_stats": report.text_length_stats,
        "department_to_intents": report.department_intent_consistency.get("department_to_intents", {}),
    }

    json_path = reports_dir / "dataset_profile.json"
    md_path = reports_dir / "dataset_profile.md"

    json_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
    md_path.write_text(build_profile_markdown(profile), encoding="utf-8")

    print(f"Profiled {profile['rows']} rows x {profile['columns']} columns.")
    print(f"SHA-256: {profile['sha256']}")
    print(f"Saved reports: {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
