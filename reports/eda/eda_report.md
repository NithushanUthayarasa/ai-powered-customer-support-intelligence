# Stage 2: Exploratory Data Analysis (EDA) Report

**Project:** AI-Powered Customer Support Intelligence & Ticket Resolution System  
**Organization:** Neirah Tech Solution  
**Dataset:** `data\raw\synthetic_support_tickets_v5.csv`  
**SHA-256:** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`

## 1. Dataset Overview

- **Records:** 5,000
- **Columns:** 6 (ticket_id, ticket_text, intent, sentiment, priority, department)
- **In-Memory Footprint:** 3,489,609 bytes (3.328 MB)

## 2. Data Quality Findings

- **Stage 1 Validation Passed:** True (`0` issues)
- **Missing Values:** 0 across all columns
- **Whitespace-Only Values:** 0 across all columns
- **Duplicate Rows / Ticket IDs / Ticket Texts:** 0 / 0 / 0
- **Department-to-Intent Consistent:** True

## 3. Class Distributions & Imbalance

### `intent`

| intent | count | percentage |
| --- | --- | --- |
| Technical | 1100 | 22.0 |
| Billing | 1050 | 21.0 |
| Account | 1000 | 20.0 |
| Service | 950 | 19.0 |
| General | 900 | 18.0 |

### `sentiment`

| sentiment | count | percentage |
| --- | --- | --- |
| Neutral | 1780 | 35.6 |
| Negative | 1653 | 33.06 |
| Positive | 1567 | 31.34 |

### `priority`

| priority | count | percentage |
| --- | --- | --- |
| Medium | 1750 | 35.0 |
| Low | 1300 | 26.0 |
| High | 1200 | 24.0 |
| Critical | 750 | 15.0 |

### `department`

| department | count | percentage |
| --- | --- | --- |
| Technical Support | 1100 | 22.0 |
| Finance | 1050 | 21.0 |
| Account Support | 1000 | 20.0 |
| Customer Service | 950 | 19.0 |
| General Support | 900 | 18.0 |

**Class Imbalance Observations:**
- `intent` and `department` are moderately balanced (18.00% to 22.00%).
- `sentiment` is nearly balanced (31.34% Positive, 33.06% Negative, 35.60% Neutral).
- `priority` shows the strongest imbalance: `Medium` (35.00%) is more than 2.3x as frequent as `Critical` (15.00%). Stratified splits and macro-F1 / per-class recall should be used in Stage 3+.

## 4. Relationships Between Targets

- **Intent vs. Department:** Deterministic 1-to-1 mapping (`Technical` ↔ `Technical Support`, `Billing` ↔ `Finance`, `Account` ↔ `Account Support`, `Service` ↔ `Customer Service`, `General` ↔ `General Support`).
- **Intent vs. Priority (Row %):**

| intent | Critical | High | Low | Medium |
| --- | --- | --- | --- | --- |
| Account | 14.0 | 26.0 | 22.0 | 38.0 |
| Billing | 17.14 | 28.57 | 18.1 | 36.19 |
| General | 2.78 | 9.44 | 53.33 | 34.44 |
| Service | 17.37 | 24.74 | 27.37 | 30.53 |
| Technical | 21.82 | 29.09 | 13.64 | 35.45 |

- **Sentiment vs. Priority (Row %):**

| sentiment | Critical | High | Low | Medium |
| --- | --- | --- | --- | --- |
| Negative | 22.87 | 28.13 | 14.82 | 34.18 |
| Neutral | 11.52 | 22.19 | 30.06 | 36.24 |
| Positive | 10.66 | 21.7 | 33.18 | 34.46 |

## 5. Text Analysis

| index | char_length | word_count |
| --- | --- | --- |
| count | 5000.0 | 5000.0 |
| mean | 220.93 | 35.66 |
| std | 66.85 | 10.79 |
| min | 36.0 | 6.0 |
| 25% | 182.0 | 29.0 |
| 50% | 228.0 | 37.0 |
| 75% | 266.0 | 43.0 |
| max | 412.0 | 66.0 |

### Top 10 Unigrams (Negations Preserved)

| term | count |
| --- | --- |
| team | 2288 |
| need | 1142 |
| hi | 983 |
| good | 934 |
| morning | 870 |
| afternoon | 737 |
| thanks | 735 |
| checking | 682 |
| right | 670 |
| support | 647 |

### Top 10 Bigrams (Negations Preserved)

| term | count |
| --- | --- |
| need assistance | 629 |
| hoping team | 509 |
| hi team | 471 |
| good afternoon | 468 |
| good morning | 466 |
| franchise stores | 261 |
| online storefront | 258 |
| logistics console | 251 |
| warehouse hub | 240 |
| clinic portal | 240 |

## 6. Synthetic Shortcut Investigation

### Exclamation Mark Distribution by Sentiment

| sentiment | tickets | with_exclamation | pct_with_exclamation | mean_exclamations | pct_with_question |
| --- | --- | --- | --- | --- | --- |
| Negative | 1653 | 105 | 6.35 | 0.064 | 31.58 |
| Neutral | 1780 | 50 | 2.81 | 0.028 | 33.26 |
| Positive | 1567 | 564 | 35.99 | 0.36 | 31.46 |

### Urgency Phrases by Priority

| phrase | total_hits | Critical_% | High_% | Medium_% | Low_% |
| --- | --- | --- | --- | --- | --- |
| today | 595 | 31.6 | 32.1 | 25.5 | 10.8 |
| down | 195 | 32.3 | 22.6 | 19.5 | 25.6 |
| blocking | 151 | 25.8 | 57.0 | 17.2 | 0.0 |
| immediately | 119 | 100.0 | 0.0 | 0.0 | 0.0 |
| outage | 99 | 76.8 | 23.2 | 0.0 | 0.0 |
| urgent | 61 | 0.0 | 70.5 | 0.0 | 29.5 |
| suspension | 43 | 32.6 | 67.4 | 0.0 | 0.0 |
| 502 | 24 | 100.0 | 0.0 | 0.0 | 0.0 |
| cannot reach | 18 | 100.0 | 0.0 | 0.0 | 0.0 |

## 7. Implications for Subsequent ML Stages

- **Intent & Department Routing:** Because `intent` and `department` have a strict 1-to-1 correspondence, predicting `intent` deterministically resolves `department` (or both can be validated for consistency).
- **Sentiment Classification:** Preserve negation words (`not`, `never`, `cannot`) and monitor reliance on punctuation cues (`!`).
- **Priority Classification:** Account for `Critical` minority class (15.0%) using stratified splits, class weighting, and macro-F1 / recall evaluation; test robustness when urgency boilerplate is masked.
- **Preprocessing Risks:** Aggressive stopword removal or stripping all punctuation before inspection can remove critical sentiment/negation signals.

## 8. Limitations

- The dataset is synthetic (`5,000` rows), so real-world noisy tickets, multi-intent messages, and out-of-vocabulary slang are not represented.
- Correlations observed in EDA (e.g., punctuation or urgency phrases) do not imply causal generalization to unseen production traffic.
