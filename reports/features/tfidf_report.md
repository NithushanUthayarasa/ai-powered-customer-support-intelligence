# Stage 5: TF-IDF Feature Extraction Report

- **Generated (UTC):** 2026-12-04T07:20:22.339947+00:00
- **Vectorizer Artifact:** `models\vectorizers\tfidf_vectorizer.joblib` (SHA-256: `4C8DD901B4FC911A76AAC1F0A2FB1D8055DFBEF766613FAF64A5B432BDB5B6F8`)
- **Fitted Exclusively On:** `data\processed\train.csv`
- **Vocabulary Size:** 8,631 features

## 1. Vectorizer Configuration

| Parameter | Value |
| --- | --- |
| `preprocessor` | `src.data.preprocessing.clean_ticket_text` |
| `ngram_range` | `(1, 2)` |
| `min_df` | `2` |
| `max_features` | `20000` |
| `sublinear_tf` | `True` |
| Excluded Columns | `ticket_id`, `department`, `intent`, `sentiment`, `priority` |

## 2. Feature Matrix Dimensions

| Split | Rows | Features | Non-Zero Entries | Density (%) | All Finite |
| --- | ---: | ---: | ---: | ---: | --- |
| `train` | 3,500 | 8,631 | 231,790 | 0.7673% | True |
| `validation` | 750 | 8,631 | 47,958 | 0.7409% | True |
| `test` | 750 | 8,631 | 48,630 | 0.7512% | True |

## 3. Leakage & Integrity Verification

- **Vocabulary & IDF Unchanged After Validation/Test Transform:** `True`
- **Saved Vectorizer Reload Verified:** `True`
- **Input Split SHA-256 Hashes (Unchanged):**
  - `data\processed\train.csv`: `5A487F1C67D9C5F36DDC338778DB07ECF99B97E024A921A4F17FE13A49055006`
  - `data\processed\validation.csv`: `CFA051D170A6B5B0593CECD90C0BECA4E6D94FE9AD4C32A2BBFF1BBEB7E4650B`
  - `data\processed\test.csv`: `29E92C6951703E5E2CC737314B8322BE5CBB7D61225454E04072E9B3A62919FB`
