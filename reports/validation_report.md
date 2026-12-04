# Dataset Validation Report

- **Generated (UTC):** 2026-12-04T04:40:53.200891+00:00
- **Dataset Path:** `data\raw\synthetic_support_tickets_v5.csv`
- **SHA-256:** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`
- **Overall Status:** **PASSED**

## Dimensions & Schema

- **Rows:** 5,000 (expected: 5000)
- **Columns:** 6
- **Exact Schema Match:** True

## Integrity Checks

- **Duplicate Rows:** 0
- **Duplicate Ticket IDs:** 0
- **Duplicate Ticket Texts:** 0
- **Department-to-Intent Consistent:** True

### Missing & Whitespace-Only Values

| Column | Missing | Whitespace-Only |
| --- | ---: | ---: |
| `ticket_id` | 0 | 0 |
| `ticket_text` | 0 | 0 |
| `intent` | 0 | 0 |
| `sentiment` | 0 | 0 |
| `priority` | 0 | 0 |
| `department` | 0 | 0 |

## Issues

- None
