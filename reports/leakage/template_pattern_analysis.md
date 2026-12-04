# Stage 3: Template-Pattern Leakage Investigation

- **Dataset:** `data/raw/synthetic_support_tickets_v5.csv` (`5,000` records)
- **SHA-256 (Before & After):** `446159F161CA7154CFCFFAC5B6F10E4AE2ADDB68B6283390CB99DEFD73184ABA`
- **Scope:** Read-only analysis of recurring 3–8 word phrases, sentence structures, cross-label spread, and representative examples.

## 1. Recurring Phrases (3–8 Words)

Top recurring n-grams (`min_df=25`) across `ticket_text`:

### Top 3-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `your team can` | 513 | 10.26% | 5 | 3 | 4 | Technical (23.0%) | Neutral (37.0%) |
| `hoping your team` | 509 | 10.18% | 5 | 3 | 4 | Technical (23.2%) | Neutral (36.5%) |
| `we want to` | 297 | 5.94% | 3 | 3 | 2 | General (68.7%) | Neutral (43.8%) |
| `we are checking` | 290 | 5.8% | 3 | 3 | 2 | General (76.6%) | Neutral (40.0%) |
| `our franchise stores` | 261 | 5.22% | 5 | 3 | 4 | General (23.0%) | Positive (37.2%) |
| `across our franchise` | 261 | 5.22% | 5 | 3 | 4 | General (23.0%) | Positive (37.2%) |

### Top 4-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `hoping your team can` | 509 | 10.18% | 5 | 3 | 4 | Technical (23.2%) | Neutral (36.5%) |
| `across our franchise stores` | 261 | 5.22% | 5 | 3 | 4 | General (23.0%) | Positive (37.2%) |
| `on our logistics console` | 251 | 5.02% | 5 | 3 | 4 | Account (23.1%) | Neutral (39.8%) |
| `on our online storefront` | 240 | 4.8% | 5 | 3 | 4 | Technical (27.5%) | Neutral (35.8%) |
| `for our clinic portal` | 240 | 4.8% | 5 | 3 | 4 | Technical (25.4%) | Neutral (34.2%) |
| `for our warehouse hub` | 240 | 4.8% | 5 | 3 | 4 | Service (22.1%) | Neutral (37.5%) |

### Top 5-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `in our fitness club system` | 236 | 4.72% | 5 | 3 | 4 | Technical (21.2%) | Neutral (40.7%) |
| `for the past three days` | 183 | 3.66% | 4 | 3 | 4 | Technical (30.6%) | Negative (43.2%) |
| `over the past two hours` | 167 | 3.34% | 4 | 3 | 4 | Technical (34.1%) | Neutral (43.1%) |
| `we have our reference details` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `have our reference details ready` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `reference details ready if needed` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |

### Top 6-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `have our reference details ready if` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `our reference details ready if needed` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `we have our reference details ready` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `we saved the confirmation timestamps on` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |
| `saved the confirmation timestamps on our` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |
| `the confirmation timestamps on our side` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |

### Top 7-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `we have our reference details ready if` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `have our reference details ready if needed` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `we saved the confirmation timestamps on our` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |
| `saved the confirmation timestamps on our side` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |
| `be though this error is really disappointing` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |
| `can be though this error is really` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |

### Top 8-Grams

| Phrase | Count | % Dataset | Intents | Sentiments | Priorities | Dominant Intent | Dominant Sentiment |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `we have our reference details ready if needed` | 153 | 3.06% | 2 | 3 | 4 | Service (56.2%) | Neutral (37.3%) |
| `we saved the confirmation timestamps on our side` | 141 | 2.82% | 2 | 3 | 4 | Service (56.0%) | Neutral (39.0%) |
| `busy support can be though this error is` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |
| `can be though this error is really disappointing` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |
| `support can be though this error is really` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |
| `how busy support can be though this error` | 137 | 2.74% | 5 | 1 | 4 | Technical (27.0%) | Negative (100.0%) |

## 2. Generic / Cross-Label Phrases vs. Distinctive Template Structures

### A. Generic / Cross-Label Boilerplate Slots (All 5 Intents & All 3 Sentiments)

| Phrase (4–6 words) | Count | Intents | Sentiments | Priorities |
| --- | ---: | ---: | ---: | ---: |
| `hoping your team can` | 509 | 5 | 3 | 4 |
| `across our franchise stores` | 261 | 5 | 3 | 4 |
| `on our logistics console` | 251 | 5 | 3 | 4 |
| `for our clinic portal` | 240 | 5 | 3 | 4 |
| `for our warehouse hub` | 240 | 5 | 3 | 4 |
| `on our online storefront` | 240 | 5 | 3 | 4 |
| `need assistance for our` | 239 | 5 | 3 | 4 |
| `across our agency dashboard` | 238 | 5 | 3 | 4 |
| `in our fitness club` | 236 | 5 | 3 | 4 |
| `in our fitness club system` | 236 | 5 | 3 | 4 |

### B. Distinctive Intent-Concentrated Structures (>= 90% in One Intent, min_df=20)

| Phrase (4–6 words) | Count | Dominant Intent | Concentration |
| --- | ---: | --- | ---: |
| `we want to know` | 99 | `General` | 100.0% |
| `want to know if` | 81 | `General` | 100.0% |
| `want to know how` | 58 | `General` | 100.0% |
| `we are checking how` | 58 | `General` | 100.0% |
| `we want to know how` | 58 | `General` | 100.0% |
| `are checking your standard` | 56 | `General` | 100.0% |
| `are checking your standard holiday` | 56 | `General` | 100.0% |
| `are checking your standard holiday operating` | 56 | `General` | 100.0% |
| `checking your standard holiday` | 56 | `General` | 100.0% |
| `checking your standard holiday operating` | 56 | `General` | 100.0% |

### C. Distinctive Sentiment-Concentrated Structures (>= 90% in One Sentiment, min_df=20)

| Phrase (4–6 words) | Count | Dominant Sentiment | Concentration |
| --- | ---: | --- | ---: |
| `be though this error` | 137 | `Negative` | 100.0% |
| `be though this error is` | 137 | `Negative` | 100.0% |
| `be though this error is really` | 137 | `Negative` | 100.0% |
| `busy support can be` | 137 | `Negative` | 100.0% |
| `busy support can be though` | 137 | `Negative` | 100.0% |
| `busy support can be though this` | 137 | `Negative` | 100.0% |
| `can be though this` | 137 | `Negative` | 100.0% |
| `can be though this error` | 137 | `Negative` | 100.0% |
| `can be though this error is` | 137 | `Negative` | 100.0% |
| `error is really disappointing` | 137 | `Negative` | 100.0% |

### D. Distinctive Priority-Concentrated Structures (>= 90% in One Priority, min_df=20)

| Phrase (4–6 words) | Count | Dominant Priority | Concentration |
| --- | ---: | --- | ---: |
| `we are checking whether` | 97 | `Low` | 100.0% |
| `want to know if` | 81 | `Low` | 100.0% |
| `as soon as possible` | 61 | `High` | 100.0% |
| `please prioritize this as` | 61 | `High` | 100.0% |
| `please prioritize this as soon` | 61 | `High` | 100.0% |
| `please prioritize this as soon as` | 61 | `High` | 100.0% |
| `prioritize this as soon` | 61 | `High` | 100.0% |
| `prioritize this as soon as` | 61 | `High` | 100.0% |
| `prioritize this as soon as possible` | 61 | `High` | 100.0% |
| `this as soon as` | 61 | `High` | 100.0% |

## 3. Sentence Structure & Slot Composition

| Structural Pattern | Count | % Dataset | Intents | Sentiments | Priorities |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opening 'Hi team,' / 'Hi,' | 983 | 19.66% | 5 | 3 | 4 |
| Opening 'Good morning,' / 'Good afternoon,' | 934 | 18.68% | 5 | 3 | 4 |
| Opening 'Hello,' | 523 | 10.46% | 5 | 3 | 4 |
| Connector ', could someone ' | 544 | 10.88% | 5 | 3 | 4 |
| Connector 'Since ...' | 1,014 | 20.28% | 5 | 3 | 4 |
| Closing 'Let me know if more details are needed.' | 62 | 1.24% | 5 | 1 | 4 |
| Closing 'Screenshots are available if they help troubleshoot.' | 68 | 1.36% | 3 | 3 | 4 |
| Closing 'Appreciate the help.' | 107 | 2.14% | 5 | 1 | 4 |

## 4. Representative Ticket Examples

### Generic Context Slot: 'in our fitness club system' (`236` matches)

- **TKT-00036** (`Technical` / `Neutral` / `Medium`): "Hi team, quick question—need assistance in our fitness club system: outbound webhooks for archived orders are throwing HTTP 400 responses."
- **TKT-00073** (`General` / `Neutral` / `Low`): "Hoping your team can share links to your documentation hub, as we are looking for beginner onboarding guides for new interns in our fitness club system and we want to plan our year-end internal schedule. Appreciate an update once checked."
- **TKT-00079** (`Billing` / `Negative` / `High`): "Thanks in advance for checking, but this ongoing snag is seriously aggravating—would you process a full reversal? A completed wire transfer triggered a 24-hour suspension warning in our fitness club system, and we have the cancellation confirmation and need funds returned."

### Generic Closing Boilerplate: 'we have our reference details ready if needed' (`153` matches)

- **TKT-00060** (`Service` / `Positive` / `Low`): "Good morning, we have really enjoyed how smooth the software feels. Could not locate the weekend schedule on the website because we wanted to check your weekend customer support hours for my individual account since this morning. Please confirm support operating hours. We have our reference details ready if needed. Thanks a lot!"
- **TKT-00089** (`Service` / `Neutral` / `High`): "Hi team, hoping your team can schedule an SLA review, as repeated unannounced service drops this week are disrupting daily work on our wholesale portal for the past three days and we need accountability on service stability. We have our reference details ready if needed."
- **TKT-00096** (`Billing` / `Positive` / `Low`): "Noticed that I noticed a small prorated credit on this month's statement for our clinic portal over the weekend. Since it aligns slightly better with our internal calendar, could someone explain that credit line item? We have our reference details ready if needed. Thank you so much—really pleased with everything else."

### Sentiment-Template Phrase: 'big fan of the platform' (`114` matches)

- **TKT-00006** (`Account` / `Positive` / `Low`): "Big fan of the platform so far—noticed that my secondary recovery email still shows as unverified on our restaurant tablet. Since just tidying up my security list, could someone confirm how to revoke old devices?"
- **TKT-00030** (`Technical` / `Positive` / `High`): "Good afternoon, big fan of the platform so far—need assistance across our franchise stores: barcode scanner integration stopped reading labels after the update over the weekend. Two different team members confirmed the same behavior."
- **TKT-00126** (`Billing` / `Positive` / `High`): "Good morning, big fan of the platform so far—multiple customer accounts are falling past due on our portal because repeated payment gateway declines are blocking client subscription renewals in our fitness club system since Monday. Please investigate the gateway declines."

### Distinctive Intent+Priority Phrase: '502 bad gateway' (`24` matches)

- **TKT-00005** (`Technical` / `Neutral` / `Critical`): "Hi team, noticed that our production website is returning 502 Bad Gateway errors for every visitor in our workspace. Since customers cannot reach our online storefront at all, could someone bring the production site back up? Screenshots are available if they help troubleshoot. Let me know if more details are needed."
- **TKT-00534** (`Technical` / `Positive` / `Critical`): "Hey, we have really enjoyed how smooth the software feels. Could someone deploy an emergency hotfix? Our production website is returning 502 bad gateway errors for every visitor for our remote team about twenty minutes ago, and all storefront revenue has stopped completely. Thanks a lot!"
- **TKT-01870** (`Technical` / `Neutral` / `Critical`): "Good morning, checking on an item—our production website is returning 502 bad gateway errors for every visitor on my personal plan over the past two hours. Right now all storefront revenue has stopped completely."

### Distinctive Priority Phrase: 'regulatory audit closes at 5 pm' (`6` matches)

- **TKT-00003** (`General` / `Positive` / `Critical`): "Hello, hoping your team can connect us with compliance immediately, as our regulatory audit closes at 5 PM today and requires your signed compliance attestation for our clinic portal and failure to submit today risks immediate service suspension. Always appreciate how solid and helpful your team has been. Need immediate attention on this."
- **TKT-00881** (`General` / `Neutral` / `Critical`): "Hello, our regulatory audit closes at 5 pm today and requires your signed compliance attestation in our workspace. Could you escalate to compliance for sign-off now?"
- **TKT-01588** (`General` / `Negative` / `Critical`): "Good afternoon, our regulatory audit closes at 5 pm today and requires your signed compliance attestation on our online storefront. Right now our regulated operations could be paused without written sign-off. This setback is dragging on way too long!"

## 5. Assessment: Generic Language vs. Shared Synthetic Templates

- **Composable Synthetic Template Architecture:** The V5 dataset is clearly constructed from modular, slot-based synthetic templates rather than purely organic prose:
  1. **Cross-label context & closing slots** (e.g., `"in our fitness club system"` [236], `"for the past three days"` [183], `"we have our reference details ready if needed"` [153], `"saved the confirmation timestamps on our side"` [141]) appear across all 5 intents and all 3 sentiments. Grouping tickets solely on these generic slots would falsely merge unrelated scenarios.
  2. **Sentiment-specific template clauses** (e.g., praise/frustration openers/closers concentrated >= 90% in `Positive` or `Negative`) are injected independently of `intent`.
  3. **Scenario/intent-specific core clauses** (e.g., `"returning 502 bad gateway"`, `"password reset emails"`, `"regulatory audit closes at 5 pm"`) carry the actual domain problem and frequently co-occur with specific `priority` levels.

## 6. Recommended Defensible Splitting Strategy

- **Do NOT group on generic cross-label slots:** Grouping by shared greetings, domain-setting nouns (`fitness club system`), or generic closing sentences would collapse thousands of distinct tickets into giant clusters and break stratification.
- **Recommended Strategy:**
  1. Use **jointly stratified splitting** (`intent|sentiment|priority`) for Train / Validation / Test (e.g., **70% / 15% / 15%** or **80% / 10% / 10%**) as the primary split so all multi-target class proportions—including `Critical` (`15.0%`)—are preserved.
  2. **Do not claim zero template leakage:** Explicitly document in Stage 3+ that without ground-truth `scenario_family_id` and `sentiment_template_id` columns, modular synthetic template clauses can appear in both train and evaluation splits.
  3. **Complement with robustness evaluation in Stage 4+:** When evaluating trained models, include a **template/shortcut stress test** (e.g., masking punctuation `!` or known sentiment/urgency boilerplate) to verify models rely on core issue semantics rather than memorized template slots.
