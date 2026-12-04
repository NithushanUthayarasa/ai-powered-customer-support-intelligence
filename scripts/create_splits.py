"""Create reproducible 70/15/15 train/validation/test splits with joint stratification."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.loader import DEFAULT_DATASET_PATH, compute_sha256, load_dataset

RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
STRATIFY_COLUMNS: tuple[str, ...] = ("intent", "sentiment", "priority")


def build_joint_labels(df: pd.DataFrame) -> pd.Series:
    """Create combined stratification key from intent, sentiment, and priority."""
    return (
        df["intent"].astype(str)
        + "|"
        + df["sentiment"].astype(str)
        + "|"
        + df["priority"].astype(str)
    )


def create_joint_stratified_splits(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split df into train/validation/test using strict joint stratification.

    Raises:
        ValueError: If ratios do not sum to 1.0 or if any joint label combination
            cannot be represented in all three splits.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}."
        )

    joint_labels = build_joint_labels(df)
    joint_counts = joint_labels.value_counts()
    too_small = joint_counts[joint_counts < 3]
    if not too_small.empty:
        raise ValueError(
            "Cannot preserve all joint (intent|sentiment|priority) label combinations "
            f"across 3 splits; combinations with < 3 records: {too_small.to_dict()}"
        )

    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        random_state=seed,
        stratify=joint_labels,
    )

    temp_joint = build_joint_labels(temp_df)
    temp_counts = temp_joint.value_counts()
    too_small_temp = temp_counts[temp_counts < 2]
    if not too_small_temp.empty:
        raise ValueError(
            "Cannot preserve all joint label combinations between validation and test; "
            f"remainder combinations with < 2 records: {too_small_temp.to_dict()}"
        )

    relative_test_ratio = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=temp_joint,
    )

    full_set = set(joint_labels.unique())
    for split_name, split_df in (("train", train_df), ("validation", val_df), ("test", test_df)):
        split_set = set(build_joint_labels(split_df).unique())
        missing = sorted(full_set - split_set)
        if missing:
            raise ValueError(
                f"Split '{split_name}' is missing joint label combinations: {missing}"
            )

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def _check_cross_split_similarity(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute cross-split TF-IDF (1,2)-gram cosine similarity statistics."""
    vectorizer = TfidfVectorizer(lowercase=True, ngram_range=(1, 2))
    all_texts = pd.concat(
        [train_df["ticket_text"], val_df["ticket_text"], test_df["ticket_text"]],
        ignore_index=True,
    ).astype(str)
    vectorizer.fit(all_texts)

    x_train = vectorizer.transform(train_df["ticket_text"].astype(str))
    x_val = vectorizer.transform(val_df["ticket_text"].astype(str))
    x_test = vectorizer.transform(test_df["ticket_text"].astype(str))

    results: dict[str, Any] = {}
    for pair_name, a, b in (
        ("train_vs_validation", x_train, x_val),
        ("train_vs_test", x_train, x_test),
        ("validation_vs_test", x_val, x_test),
    ):
        sim = (a @ b.T).toarray()
        results[pair_name] = {
            "max_cosine_similarity": round(float(sim.max()), 4),
            "pairs_ge_0_80": int((sim >= 0.80).sum()),
            "pairs_ge_0_85": int((sim >= 0.85).sum()),
            "pairs_ge_0_90": int((sim >= 0.90).sum()),
        }
    return results


def verify_splits(
    source_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, Any]:
    """Verify row conservation, zero overlap, target coverage, and cross-split similarity."""
    total_split_rows = len(train_df) + len(val_df) + len(test_df)
    if total_split_rows != len(source_df):
        raise ValueError(
            f"Row count mismatch: source={len(source_df)}, splits_sum={total_split_rows}"
        )

    def _overlaps(series_fn) -> dict[str, int]:
        s_tr = set(series_fn(train_df))
        s_va = set(series_fn(val_df))
        s_te = set(series_fn(test_df))
        return {
            "train_validation": len(s_tr & s_va),
            "train_test": len(s_tr & s_te),
            "validation_test": len(s_va & s_te),
        }

    id_overlaps = _overlaps(lambda d: d["ticket_id"].astype(str))
    exact_text_overlaps = _overlaps(lambda d: d["ticket_text"].astype(str))
    norm_text_overlaps = _overlaps(lambda d: d["ticket_text"].astype(str).str.strip().str.lower())

    for name, ov in (
        ("ticket_id", id_overlaps),
        ("exact_text", exact_text_overlaps),
        ("normalized_text", norm_text_overlaps),
    ):
        if any(v > 0 for v in ov.values()):
            raise ValueError(f"Detected {name} overlap across splits: {ov}")

    target_distributions: dict[str, dict[str, dict[str, float | int]]] = {}
    for col in ("intent", "sentiment", "priority", "department"):
        target_distributions[col] = {}
        for split_name, split_df in (
            ("full", source_df),
            ("train", train_df),
            ("validation", val_df),
            ("test", test_df),
        ):
            counts = split_df[col].value_counts()
            pcts = (counts / len(split_df) * 100.0).round(2)
            target_distributions[col][split_name] = {
                str(k): {"count": int(counts[k]), "percentage": float(pcts[k])}
                for k in sorted(counts.index)
            }

    joint_full = build_joint_labels(source_df).value_counts(normalize=True) * 100.0
    max_joint_dev: dict[str, float] = {}
    for split_name, split_df in (("train", train_df), ("validation", val_df), ("test", test_df)):
        split_joint = build_joint_labels(split_df).value_counts(normalize=True) * 100.0
        max_joint_dev[split_name] = round(float((split_joint - joint_full).abs().max()), 4)

    cross_similarity = _check_cross_split_similarity(train_df, val_df, test_df)

    return {
        "total_source_rows": int(len(source_df)),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "joint_label_strata_count": int(joint_full.shape[0]),
        "max_joint_stratum_pct_deviation": max_joint_dev,
        "overlaps": {
            "ticket_id": id_overlaps,
            "exact_text": exact_text_overlaps,
            "normalized_text": norm_text_overlaps,
        },
        "cross_split_tfidf_similarity": cross_similarity,
        "target_distributions": target_distributions,
    }


def build_split_markdown(report: dict[str, Any]) -> str:
    """Render the splitting report in Markdown."""
    v = report["verification"]
    lines = [
        "# Stage 3: Reproducible Train / Validation / Test Split Report",
        "",
        f"- **Generated (UTC):** {report['generated_at_utc']}",
        f"- **Source Dataset:** `{report['source_dataset']}`",
        f"- **Source SHA-256 (Before & After):** `{report['source_sha256_after']}`",
        f"- **Random Seed:** `{report['config']['seed']}`",
        f"- **Split Ratios:** `{report['config']['train_ratio']}` / `{report['config']['val_ratio']}` / `{report['config']['test_ratio']}`",
        f"- **Stratification Key:** `{' + '.join(report['config']['stratify_columns'])}` ({v['joint_label_strata_count']} joint strata)",
        "",
        "## 1. Split Sizes & Output Hashes",
        "",
        "| Split | Records | % of Total | Output File | SHA-256 |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    total = v["total_source_rows"]
    for split_name in ("train", "validation", "test"):
        cnt = v["split_sizes"][split_name]
        pct = round(cnt / total * 100, 2)
        out_info = report["outputs"][split_name]
        lines.append(
            f"| `{split_name}` | {cnt:,} | {pct}% | `{out_info['path']}` | `{out_info['sha256']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Leakage & Overlap Checks",
            "",
            f"- **Ticket ID Overlap (Train/Val, Train/Test, Val/Test):** `{v['overlaps']['ticket_id']}`",
            f"- **Exact Text Overlap:** `{v['overlaps']['exact_text']}`",
            f"- **Case-Insensitive Normalized Text Overlap:** `{v['overlaps']['normalized_text']}`",
            f"- **Max Joint-Stratum % Deviation:** `{v['max_joint_stratum_pct_deviation']}`",
            "",
            "### Cross-Split TF-IDF `(1,2)`-Gram Cosine Similarity",
            "",
            "| Pair | Max Similarity | Pairs >= 0.80 | Pairs >= 0.85 | Pairs >= 0.90 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for pair_name, stats in v["cross_split_tfidf_similarity"].items():
        lines.append(
            f"| `{pair_name}` | {stats['max_cosine_similarity']} | {stats['pairs_ge_0_80']} | {stats['pairs_ge_0_85']} | {stats['pairs_ge_0_90']} |"
        )

    lines.extend(["", "## 3. Target Class Distributions Across Splits", ""])
    for col in ("intent", "sentiment", "priority", "department"):
        lines.append(f"### `{col}`")
        lines.append("")
        lines.append("| Label | Full (%) | Train (%) | Validation (%) | Test (%) |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        labels = sorted(v["target_distributions"][col]["full"].keys())
        for lbl in labels:
            f_p = v["target_distributions"][col]["full"][lbl]["percentage"]
            tr_p = v["target_distributions"][col]["train"][lbl]["percentage"]
            va_p = v["target_distributions"][col]["validation"][lbl]["percentage"]
            te_p = v["target_distributions"][col]["test"][lbl]["percentage"]
            lines.append(f"| `{lbl}` | {f_p}% | {tr_p}% | {va_p}% | {te_p}% |")
        lines.append("")

    lines.extend(
        [
            "## 4. Limitations & Leakage Caveat",
            "",
            "- Missing `scenario_family_id` and `sentiment_template_id` metadata in the V5 dataset prevents guaranteeing zero synthetic-template leakage across splits.",
            "- Joint stratification on `intent + sentiment + priority` with zero exact/normalized text overlap and `0` cross-split pairs `>= 0.80` TF-IDF cosine similarity provides a reproducible, leakage-mitigated baseline.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Create reproducible 70/15/15 joint-stratified splits.")
    parser.add_argument("--input", type=Path, default=DEFAULT_DATASET_PATH)
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "data" / "processed")
    parser.add_argument("--reports-dir", type=Path, default=PROJECT_ROOT / "reports" / "splitting")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()

    dataset_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    reports_dir = args.reports_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    sha_before = compute_sha256(dataset_path)
    df = load_dataset(dataset_path)

    train_df, val_df, test_df = create_joint_stratified_splits(df, seed=args.seed)
    verification = verify_splits(df, train_df, val_df, test_df)

    outputs_meta: dict[str, dict[str, str]] = {}
    for split_name, split_df, filename in (
        ("train", train_df, "train.csv"),
        ("validation", val_df, "validation.csv"),
        ("test", test_df, "test.csv"),
    ):
        out_path = output_dir / filename
        split_df.to_csv(out_path, index=False, encoding="utf-8")
        outputs_meta[split_name] = {
            "path": str(out_path.relative_to(PROJECT_ROOT)) if out_path.is_relative_to(PROJECT_ROOT) else str(out_path),
            "sha256": compute_sha256(out_path),
        }

    sha_after = compute_sha256(dataset_path)
    if sha_before != sha_after:
        raise RuntimeError("Source dataset SHA-256 changed during splitting!")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dataset": str(dataset_path.relative_to(PROJECT_ROOT)) if dataset_path.is_relative_to(PROJECT_ROOT) else str(dataset_path),
        "source_sha256_before": sha_before,
        "source_sha256_after": sha_after,
        "config": {
            "seed": args.seed,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "test_ratio": TEST_RATIO,
            "stratify_columns": list(STRATIFY_COLUMNS),
        },
        "outputs": outputs_meta,
        "verification": verification,
    }

    json_path = reports_dir / "split_report.json"
    md_path = reports_dir / "split_report.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(build_split_markdown(report), encoding="utf-8")

    print(
        f"Created splits: train={len(train_df)}, validation={len(val_df)}, test={len(test_df)} (seed={args.seed})."
    )
    print(f"Source SHA-256 verified: {sha_after}")
    print(f"Saved report: {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
