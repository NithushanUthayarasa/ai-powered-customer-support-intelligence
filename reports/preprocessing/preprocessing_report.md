# Stage 4: Reusable Preprocessing & Target Encoding Report

**Project:** AI-Powered Customer Support Intelligence & Ticket Resolution System  
**Organization:** Neirah Tech Solution  
**Module:** `src/data/preprocessing.py`

## 1. Conservative Text Preprocessing (`clean_ticket_text`, `preprocess_texts`)

Based on Stage 2 EDA and Stage 3 leakage findings, text preprocessing is intentionally minimal and non-destructive:

- **Unicode & Quote Normalization:** Applies NFKC normalization and standardizes smart quotes/apostrophes (`’` → `'`, `“”` → `"`).
- **Em/En-Dash Separation:** Replaces `—` and `–` with spaces (`" "`) so adjacent words in synthetic templates (e.g., `"so far—noticed"`) do not merge into single out-of-vocabulary tokens.
- **Lowercasing & Whitespace Collapsing:** Lowercases text (configurable via `lowercase=True`) and collapses repeated whitespace.
- **Explicitly Preserved:**
  - Negation terms (`not`, `never`, `cannot`, `no`, `n't`).
  - Meaningful punctuation (`!`, `?`, `.`, `,`) — preserved so downstream stages can test both with and without punctuation shortcuts.
  - Numbers and incident codes (`502`, `400`, `24-hour`) and urgency terms (`immediately`, `asap`, `urgent`, `outage`).
- **Not Applied:** No stopword removal, no stemming/lemmatization, no TF-IDF fitting, and no mutation of raw or split CSVs.

## 2. Deterministic Target Label Encodings

Explicit, reversible integer mappings are defined for all three classification targets while preserving original string labels in `encode_targets()`:

| Target | Mapping (`label -> id`) | Rationale |
| --- | --- | --- |
| `intent` | `Account: 0, Billing: 1, General: 2, Service: 3, Technical: 4` | Alphabetical deterministic order |
| `sentiment` | `Negative: 0, Neutral: 1, Positive: 2` | Natural polarity order |
| `priority` | `Low: 0, Medium: 1, High: 2, Critical: 3` | Ordinal severity order |

- **Error Handling:** Missing values or unknown labels/IDs raise explicit `ValueError` exceptions rather than silently mapping to fallback values.

## 3. Deterministic Department Mapping

Verified across all splits (`train.csv`, `validation.csv`, `test.csv`) that each `intent` maps 1-to-1 to a single `department`:

| `intent` | `department` |
| --- | --- |
| `Account` | `Account Support` |
| `Billing` | `Finance` |
| `General` | `General Support` |
| `Service` | `Customer Service` |
| `Technical` | `Technical Support` |

Because this relationship is 100% deterministic, `map_intent_to_department()` and `verify_intent_department_mapping()` replace the need for a separate department classifier.

## 4. Limitations

- Em/en-dash spacing assumes dashes separate clauses rather than compound identifiers; hyphenated terms (`24-hour`, `TKT-00001`) are left intact.
- Preserving `!` and urgency boilerplate retains potential synthetic shortcut signals; Stage 5+ evaluation should include robustness/masking checks alongside standard metrics.
