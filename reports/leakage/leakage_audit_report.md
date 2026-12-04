# Stage 2.5: Leakage-Risk Audit & Splitting Strategy Report

- **Generated (UTC):** 2026-12-04T06:13:07.578712+00:00
- **Dataset:** `data\raw\synthetic_support_tickets_v5.csv`
- **SHA-256 (Before & After):** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`
- **Records:** 5,000

## 1. Methodology & Thresholds

- **Exact & Case-Insensitive Duplicates:** Checked raw `ticket_text` and lowercased/stripped `ticket_text`.
- **Repeated Structures:** Extracted top 4-grams and 5-grams using `CountVectorizer` (`min_df=5`).
- **Near-Duplicate Similarity:** Computed pairwise cosine similarity over TF-IDF (`ngram_range=(1, 2)`, L2-normalized) across thresholds `0.80`, `0.85`, `0.90`, and `0.95`.
- **Connected Components:** Constructed undirected graphs where edges connect ticket pairs with `cosine_similarity >= threshold`, then extracted connected components.
- **Stratification Feasibility:** Evaluated 5-fold `StratifiedGroupKFold` on a joint `intent|sentiment|priority` stratum using the connected components as groups.

## 2. Duplicate & Repeated Structure Findings

- **Exact Duplicate Ticket Texts:** 0
- **Case-Insensitive Duplicate Ticket Texts:** 0
- **Pairwise Cosine Similarity (off-diagonal):** max = `0.7396`, p99.9 = `0.5286`, p99 = `0.2183`, mean = `0.0272`

### Top Repeated 5-Grams

| 5-Gram | Count |
| --- | ---: |
| `in our fitness club system` | 236 |
| `for the past three days` | 183 |
| `over the past two hours` | 167 |
| `have our reference details ready` | 153 |
| `reference details ready if needed` | 153 |
| `we have our reference details` | 153 |
| `our reference details ready if` | 153 |
| `saved the confirmation timestamps on` | 141 |
| `confirmation timestamps on our side` | 141 |
| `the confirmation timestamps on our` | 141 |

## 3. Similarity Thresholds & Group-Size Distributions

| Threshold | Similar Pairs | Tickets w/ Neighbor (%) | Multi-Ticket Groups | Isolated Tickets | Largest Group |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 0 | 0 (0.0%) | 0 | 5,000 | 1 |
| 0.85 | 0 | 0 (0.0%) | 0 | 5,000 | 1 |
| 0.90 | 0 | 0 (0.0%) | 0 | 5,000 | 1 |
| 0.95 | 0 | 0 (0.0%) | 0 | 5,000 | 1 |

### Group-Size Buckets by Threshold

| Threshold | Size 1 (Isolated) | Size 2 | Size 3-5 | Size 6-20 | Size 21+ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.80 | 5,000 | 0 | 0 | 0 | 0 |
| 0.85 | 5,000 | 0 | 0 | 0 | 0 |
| 0.90 | 5,000 | 0 | 0 | 0 | 0 |
| 0.95 | 5,000 | 0 | 0 | 0 | 0 |

## 4. Label Distribution Within Groups & Cross-Label Similarity

| Threshold | Diff-Intent Pairs | Diff-Sentiment Pairs | Diff-Priority Pairs | Single-Intent Groups / Multi-Groups |
| ---: | ---: | ---: | ---: | ---: |
| 0.80 | 0 | 0 | 0 | 0 / 0 |
| 0.85 | 0 | 0 | 0 | 0 / 0 |
| 0.90 | 0 | 0 | 0 | 0 / 0 |
| 0.95 | 0 | 0 | 0 | 0 / 0 |

## 5. StratifiedGroupKFold Feasibility (5-Fold, Joint Target)

| Threshold | Fold Sizes | Max Intent Dev (%) | Max Sentiment Dev (%) | Max Priority Dev (%) |
| ---: | --- | ---: | ---: | ---: |
| 0.80 | `[999, 1001, 1001, 1000, 999]` | 0.082 | 0.04 | 0.085 |
| 0.85 | `[999, 1001, 1001, 1000, 999]` | 0.082 | 0.04 | 0.085 |
| 0.90 | `[999, 1001, 1001, 1000, 999]` | 0.082 | 0.04 | 0.085 |
| 0.95 | `[999, 1001, 1001, 1000, 999]` | 0.082 | 0.04 | 0.085 |

## 6. Potential Leakage Risks & Limitations

- **Template & Boilerplate Overlap:** Repeated 5-grams and near-duplicate clusters indicate shared synthetic phrasing/templates across tickets. Standard random or purely stratified splitting can place near-identical phrasing in both train and validation/test sets, inflating offline metrics.
- **Cross-Label Similar Wording:** Similar phrasing can appear across different `sentiment` or `priority` labels (e.g., same scenario template with different sentiment/urgency clauses).
- **Limitations of Approximate Text-Based Grouping:**
  - TF-IDF cosine similarity is only a surface lexical proxy and **does not guarantee zero leakage** of underlying scenario-family or sentiment-template generation rules.
  - Lower thresholds (e.g., `0.80`) can chain unrelated tickets into giant connected components (the "chaining" effect), degrading stratification balance if a single component becomes too large.
  - Higher thresholds (e.g., `0.95`) only catch near-verbatim duplicates and leave moderate paraphrases ungrouped.

## 7. Recommended Train / Validation / Test Splitting Strategy

- **Empirical Finding:** The maximum off-diagonal TF-IDF `(1,2)`-gram cosine similarity in this dataset is `0.7396`, so **0 pairs** reach the `0.80`, `0.85`, `0.90`, or `0.95` thresholds (all 5,000 tickets form singleton groups).
- **Recommended Approach:** Use **jointly stratified splitting** on `intent|sentiment|priority` (e.g., 70% Train / 15% Validation / 15% Test, or 80% / 10% / 10%), which preserves class distributions within `<= 0.085%` deviation across 5 folds.
- **Optional Extra Safeguard:** If approximate lexical grouping is desired to cluster shared boilerplate/scenario clauses, either lower the TF-IDF similarity threshold below `0.74` (after inspecting chaining behavior) or group on extracted core-issue / n-gram signatures before applying `StratifiedGroupKFold`.
- **Important Caveat:** Repeated 5-gram templates exist across tickets (`max` 236 occurrences), and neither stratified splitting nor approximate text-similarity grouping guarantees zero scenario-family or sentiment-template leakage in the absence of ground-truth generation metadata.
