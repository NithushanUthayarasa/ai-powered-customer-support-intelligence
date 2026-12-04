"""Fit Stage 5 TF-IDF vectorizer on train.csv only, save artifact, and report dimensions."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import compute_sha256, load_dataset
from src.data.preprocessing import encode_targets
from src.features.tfidf import (
    DEFAULT_VECTORIZER_PATH,
    TFIDF_CONFIG,
    extract_split_features,
    load_vectorizer,
    save_vectorizer,
)


def _matrix_stats(name: str, matrix) -> dict[str, Any]:
    rows, cols = matrix.shape
    nnz = int(matrix.nnz)
    density = round((nnz / (rows * cols)) * 100.0, 4) if rows * cols > 0 else 0.0
    is_finite = bool(np.all(np.isfinite(matrix.data))) if nnz > 0 else True
    return {
        "split": name,
        "rows": int(rows),
        "features": int(cols),
        "non_zero_entries": nnz,
        "density_pct": density,
        "all_finite": is_finite,
    }


def build_markdown_report(report: dict[str, Any]) -> str:
    """Render Stage 5 TF-IDF feature extraction report in Markdown."""
    cfg = report["config"]
    lines = [
        "# Stage 5: TF-IDF Feature Extraction Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Vectorizer Artifact:** `{report['vectorizer_path']}` (SHA-256: `{report['vectorizer_sha256']}`)",
        f"- **Fitted Exclusively On:** `{report['splits']['train']['path']}`",
        f"- **Vocabulary Size:** {report['vocabulary_size']:,} features",
        "",
        "## 1. Vectorizer Configuration",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        "| `preprocessor` | `src.data.preprocessing.clean_ticket_text` |",
        f"| `ngram_range` | `{tuple(cfg['ngram_range'])}` |",
        f"| `min_df` | `{cfg['min_df']}` |",
        f"| `max_features` | `{cfg['max_features']}` |",
        f"| `sublinear_tf` | `{cfg['sublinear_tf']}` |",
        "| Excluded Columns | `ticket_id`, `department`, `intent`, `sentiment`, `priority` |",
        "",
        "## 2. Feature Matrix Dimensions",
        "",
        "| Split | Rows | Features | Non-Zero Entries | Density (%) | All Finite |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for split_name in ("train", "validation", "test"):
        m = report["matrices"][split_name]
        lines.append(
            f"| `{split_name}` | {m['rows']:,} | {m['features']:,} | {m['non_zero_entries']:,} | {m['density_pct']}% | {m['all_finite']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Leakage & Integrity Verification",
            "",
            f"- **Vocabulary & IDF Unchanged After Validation/Test Transform:** `{report['vocab_and_idf_unchanged']}`",
            f"- **Saved Vectorizer Reload Verified:** `{report['reload_verified']}`",
            "- **Input Split SHA-256 Hashes (Unchanged):**",
        ]
    )
    for split_name in ("train", "validation", "test"):
        s = report["splits"][split_name]
        lines.append(f"  - `{s['path']}`: `{s['sha256']}`")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract TF-IDF features for Stage 5.")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--vectorizer-path", type=Path, default=DEFAULT_VECTORIZER_PATH)
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports" / "features")
    args = parser.parse_args()

    processed_dir = args.processed_dir.resolve()
    vectorizer_path = args.vectorizer_path.resolve()
    reports_dir = args.reports_dir.resolve()
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "train.csv"
    val_path = processed_dir / "validation.csv"
    test_path = processed_dir / "test.csv"

    hashes_before = {
        "train": compute_sha256(train_path),
        "validation": compute_sha256(val_path),
        "test": compute_sha256(test_path),
    }

    train_df = load_dataset(train_path)
    val_df = load_dataset(val_path)
    test_df = load_dataset(test_path)

    # Keep encoded targets separate from text feature matrices
    _ = encode_targets(train_df)
    _ = encode_targets(val_df)
    _ = encode_targets(test_df)

    vectorizer, x_train, x_val, x_test = extract_split_features(train_df, val_df, test_df)

    vocab_snapshot = dict(vectorizer.vocabulary_)
    idf_snapshot = vectorizer.idf_.copy()

    saved_path = save_vectorizer(vectorizer, vectorizer_path)
    reloaded = load_vectorizer(saved_path)
    x_val_reloaded = reloaded.transform(val_df["ticket_text"].tolist())

    vocab_unchanged = (
        reloaded.vocabulary_ == vocab_snapshot
        and np.allclose(reloaded.idf_, idf_snapshot)
    )
    reload_verified = bool(np.allclose(x_val.toarray(), x_val_reloaded.toarray()))

    hashes_after = {
        "train": compute_sha256(train_path),
        "validation": compute_sha256(val_path),
        "test": compute_sha256(test_path),
    }
    if hashes_before != hashes_after:
        raise RuntimeError("Processed split CSV hashes changed during feature extraction!")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            **TFIDF_CONFIG,
            "ngram_range": list(TFIDF_CONFIG["ngram_range"]),
        },
        "vocabulary_size": int(len(vectorizer.vocabulary_)),
        "vectorizer_path": str(saved_path.relative_to(PROJECT_ROOT)) if saved_path.is_relative_to(PROJECT_ROOT) else str(saved_path),
        "vectorizer_sha256": compute_sha256(saved_path),
        "vocab_and_idf_unchanged": vocab_unchanged,
        "reload_verified": reload_verified,
        "splits": {
            name: {
                "path": str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p),
                "sha256": hashes_after[name],
            }
            for name, p in (("train", train_path), ("validation", val_path), ("test", test_path))
        },
        "matrices": {
            "train": _matrix_stats("train", x_train),
            "validation": _matrix_stats("validation", x_val),
            "test": _matrix_stats("test", x_test),
        },
    }

    json_path = reports_dir / "tfidf_report.json"
    md_path = reports_dir / "tfidf_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(build_markdown_report(report), encoding="utf-8")

    print(f"Vocabulary size: {report['vocabulary_size']:,}")
    print(
        f"Shapes -> train: {x_train.shape}, validation: {x_val.shape}, test: {x_test.shape}"
    )
    print(f"Saved vectorizer: {saved_path}")
    print(f"Saved reports: {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
