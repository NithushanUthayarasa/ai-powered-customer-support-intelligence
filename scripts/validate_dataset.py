"""Run Stage 1 validation checks on the dataset and write a report inside reports/."""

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
from src.data.validation import validate_dataset


def build_validation_markdown(payload: dict) -> str:
    """Format the validation payload as a Markdown report."""
    report = payload["validation"]
    status = "PASSED" if report["passed"] else "FAILED"
    lines = [
        "# Dataset Validation Report",
        "",
        f"- **Generated (UTC):** {payload['generated_at_utc']}",
        f"- **Dataset Path:** `{payload['dataset_path']}`",
        f"- **SHA-256:** `{payload['sha256']}`",
        f"- **Overall Status:** **{status}**",
        "",
        "## Dimensions & Schema",
        "",
        f"- **Rows:** {report['dimensions']['rows']:,} (expected: {report['dimensions']['expected_rows']})",
        f"- **Columns:** {report['dimensions']['columns']}",
        f"- **Exact Schema Match:** {report['schema']['exact_order_match']}",
        "",
        "## Integrity Checks",
        "",
        f"- **Duplicate Rows:** {report['duplicates']['duplicate_rows']}",
        f"- **Duplicate Ticket IDs:** {report['duplicates']['duplicate_ticket_ids']}",
        f"- **Duplicate Ticket Texts:** {report['duplicates']['duplicate_ticket_texts']}",
        f"- **Department-to-Intent Consistent:** {report['department_intent_consistency'].get('is_consistent')}",
        "",
        "### Missing & Whitespace-Only Values",
        "",
        "| Column | Missing | Whitespace-Only |",
        "| --- | ---: | ---: |",
    ]
    for col in report["schema"]["actual_columns"]:
        lines.append(
            f"| `{col}` | {report['missing_values'][col]} | {report['whitespace_only_values'][col]} |"
        )

    lines.extend(["", "## Issues", ""])
    if report["issues"]:
        for issue in report["issues"]:
            lines.append(f"- {issue}")
    else:
        lines.append("- None")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate support tickets dataset and save report to reports/.")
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
    parser.add_argument(
        "--expected-rows",
        type=int,
        default=5000,
        help="Expected number of rows in the dataset.",
    )
    args = parser.parse_args()

    dataset_path = args.input.resolve()
    reports_dir = args.reports_dir.resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(dataset_path)
    report = validate_dataset(df, expected_rows=args.expected_rows)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path.relative_to(PROJECT_ROOT)) if dataset_path.is_relative_to(PROJECT_ROOT) else str(dataset_path),
        "sha256": compute_sha256(dataset_path),
        "validation": report.to_dict(),
    }

    json_path = reports_dir / "validation_report.json"
    md_path = reports_dir / "validation_report.md"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md_path.write_text(build_validation_markdown(payload), encoding="utf-8")

    print(f"Validation status: {'PASSED' if report.passed else 'FAILED'}")
    print(f"Issues count: {len(report.issues)}")
    for issue in report.issues:
        print(f"  - {issue}")
    print(f"Saved reports: {json_path} and {md_path}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
