# Dataset Profile Report

- **Generated (UTC):** 2026-12-04T04:40:52.141385+00:00
- **Dataset Path:** `data\raw\synthetic_support_tickets_v5.csv`
- **File Size (bytes):** 1,366,227
- **SHA-256:** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`
- **Dimensions:** 5,000 rows x 6 columns

## Columns & Data Types

| Column | Dtype | Missing | Whitespace-Only | Unique Values |
| --- | --- | ---: | ---: | ---: |
| `ticket_id` | `object` | 0 | 0 | 5000 |
| `ticket_text` | `object` | 0 | 0 | 5000 |
| `intent` | `object` | 0 | 0 | 5 |
| `sentiment` | `object` | 0 | 0 | 3 |
| `priority` | `object` | 0 | 0 | 4 |
| `department` | `object` | 0 | 0 | 5 |

## Class Distributions

### `intent`

| Label | Count | Percentage |
| --- | ---: | ---: |
| `Technical` | 1,100 | 22.00% |
| `Billing` | 1,050 | 21.00% |
| `Account` | 1,000 | 20.00% |
| `Service` | 950 | 19.00% |
| `General` | 900 | 18.00% |

### `sentiment`

| Label | Count | Percentage |
| --- | ---: | ---: |
| `Neutral` | 1,780 | 35.60% |
| `Negative` | 1,653 | 33.06% |
| `Positive` | 1,567 | 31.34% |

### `priority`

| Label | Count | Percentage |
| --- | ---: | ---: |
| `Medium` | 1,750 | 35.00% |
| `Low` | 1,300 | 26.00% |
| `High` | 1,200 | 24.00% |
| `Critical` | 750 | 15.00% |

### `department`

| Label | Count | Percentage |
| --- | ---: | ---: |
| `Technical Support` | 1,100 | 22.00% |
| `Finance` | 1,050 | 21.00% |
| `Account Support` | 1,000 | 20.00% |
| `Customer Service` | 950 | 19.00% |
| `General Support` | 900 | 18.00% |

## Ticket Text Length Statistics

| Metric | Min | P25 | Median | Mean | P75 | Max | Std |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Characters | 36 | 182.0 | 228.0 | 220.93 | 266.0 | 412 | 66.85 |
| Words | 6 | 29.0 | 37.0 | 35.66 | 43.0 | 66 | 10.79 |
