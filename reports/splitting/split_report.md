# Stage 3: Reproducible Train / Validation / Test Split Report

- **Generated (UTC):** 2026-12-04T06:24:15.639307+00:00
- **Source Dataset:** `data\raw\synthetic_support_tickets_v5.csv`
- **Source SHA-256 (Before & After):** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`
- **Random Seed:** `42`
- **Split Ratios:** `0.7` / `0.15` / `0.15`
- **Stratification Key:** `intent + sentiment + priority` (60 joint strata)

## 1. Split Sizes & Output Hashes

| Split | Records | % of Total | Output File | SHA-256 |
| --- | ---: | ---: | --- | --- |
| `train` | 3,500 | 70.0% | `data\processed\train.csv` | `5A487F1C67D9C5F36DDC338778DB07ECF99B97E024A921A4F17FE13A49055006` |
| `validation` | 750 | 15.0% | `data\processed\validation.csv` | `CFA051D170A6B5B0593CECD90C0BECA4E6D94FE9AD4C32A2BBFF1BBEB7E4650B` |
| `test` | 750 | 15.0% | `data\processed\test.csv` | `29E92C6951703E5E2CC737314B8322BE5CBB7D61225454E04072E9B3A62919FB` |

## 2. Leakage & Overlap Checks

- **Ticket ID Overlap (Train/Val, Train/Test, Val/Test):** `{'train_validation': 0, 'train_test': 0, 'validation_test': 0}`
- **Exact Text Overlap:** `{'train_validation': 0, 'train_test': 0, 'validation_test': 0}`
- **Case-Insensitive Normalized Text Overlap:** `{'train_validation': 0, 'train_test': 0, 'validation_test': 0}`
- **Max Joint-Stratum % Deviation:** `{'train': 0.0143, 'validation': 0.1, 'test': 0.1}`

### Cross-Split TF-IDF `(1,2)`-Gram Cosine Similarity

| Pair | Max Similarity | Pairs >= 0.80 | Pairs >= 0.85 | Pairs >= 0.90 |
| --- | ---: | ---: | ---: | ---: |
| `train_vs_validation` | 0.7367 | 0 | 0 | 0 |
| `train_vs_test` | 0.7391 | 0 | 0 | 0 |
| `validation_vs_test` | 0.7354 | 0 | 0 | 0 |

## 3. Target Class Distributions Across Splits

### `intent`

| Label | Full (%) | Train (%) | Validation (%) | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| `Account` | 20.0% | 20.0% | 20.13% | 19.87% |
| `Billing` | 21.0% | 21.03% | 21.2% | 20.67% |
| `General` | 18.0% | 18.0% | 18.0% | 18.0% |
| `Service` | 19.0% | 19.0% | 18.8% | 19.2% |
| `Technical` | 22.0% | 21.97% | 21.87% | 22.27% |

### `sentiment`

| Label | Full (%) | Train (%) | Validation (%) | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| `Negative` | 33.06% | 33.09% | 33.07% | 32.93% |
| `Neutral` | 35.6% | 35.57% | 35.73% | 35.6% |
| `Positive` | 31.34% | 31.34% | 31.2% | 31.47% |

### `priority`

| Label | Full (%) | Train (%) | Validation (%) | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| `Critical` | 15.0% | 15.0% | 15.07% | 14.93% |
| `High` | 24.0% | 24.03% | 24.13% | 23.73% |
| `Low` | 26.0% | 25.97% | 25.87% | 26.27% |
| `Medium` | 35.0% | 35.0% | 34.93% | 35.07% |

### `department`

| Label | Full (%) | Train (%) | Validation (%) | Test (%) |
| --- | ---: | ---: | ---: | ---: |
| `Account Support` | 20.0% | 20.0% | 20.13% | 19.87% |
| `Customer Service` | 19.0% | 19.0% | 18.8% | 19.2% |
| `Finance` | 21.0% | 21.03% | 21.2% | 20.67% |
| `General Support` | 18.0% | 18.0% | 18.0% | 18.0% |
| `Technical Support` | 22.0% | 21.97% | 21.87% | 22.27% |

## 4. Limitations & Leakage Caveat

- Missing `scenario_family_id` and `sentiment_template_id` metadata in the V5 dataset prevents guaranteeing zero synthetic-template leakage across splits.
- Joint stratification on `intent + sentiment + priority` with zero exact/normalized text overlap and `0` cross-split pairs `>= 0.80` TF-IDF cosine similarity provides a reproducible, leakage-mitigated baseline.
