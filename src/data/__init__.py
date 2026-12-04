"""Data loading and validation utilities for Stage 1."""

from src.data.loader import (
    DEFAULT_DATASET_PATH,
    EXPECTED_COLUMNS,
    compute_sha256,
    load_dataset,
)
from src.data.preprocessing import (
    ID_TO_INTENT,
    ID_TO_PRIORITY,
    ID_TO_SENTIMENT,
    INTENT_TO_DEPARTMENT,
    INTENT_TO_ID,
    PRIORITY_TO_ID,
    SENTIMENT_TO_ID,
    clean_ticket_text,
    decode_target,
    encode_target,
    encode_targets,
    map_intent_to_department,
    preprocess_texts,
    verify_intent_department_mapping,
)
from src.data.validation import (
    TARGET_COLUMNS,
    ValidationReport,
    validate_dataset,
)

__all__ = [
    "DEFAULT_DATASET_PATH",
    "EXPECTED_COLUMNS",
    "ID_TO_INTENT",
    "ID_TO_PRIORITY",
    "ID_TO_SENTIMENT",
    "INTENT_TO_DEPARTMENT",
    "INTENT_TO_ID",
    "PRIORITY_TO_ID",
    "SENTIMENT_TO_ID",
    "TARGET_COLUMNS",
    "ValidationReport",
    "clean_ticket_text",
    "compute_sha256",
    "decode_target",
    "encode_target",
    "encode_targets",
    "load_dataset",
    "map_intent_to_department",
    "preprocess_texts",
    "validate_dataset",
    "verify_intent_department_mapping",
]
