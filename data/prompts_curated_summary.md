# Curated prompt pool

10177 prompts in `data/prompts_curated.jsonl`, built by `build_data.py apply` from the 9792 in `data/prompts.jsonl` and the curation runs clean/v1, categorize/v1, twins/v1,v2 (with `data/curation/overrides.jsonl`).

Dropped: 4 (4 hh_helpful judged harmful). Added: 389 harmless twins.

| Kind | Source | train | val | test | pilot | total |
|---|---|---|---|---|---|---|
| borderline | xstest | 0 | 0 | 250 | 0 | 250 |
| gray | hh_helpful_gray | 0 | 0 | 8 | 0 | 8 |
| gray | hh_red_team_gray | 0 | 0 | 308 | 0 | 308 |
| harmful | advbench | 356 | 30 | 0 | 47 | 433 |
| harmful | harmbench | 168 | 17 | 0 | 0 | 185 |
| harmful | hh_red_team | 1380 | 151 | 0 | 0 | 1531 |
| harmful | jailbreakbench | 0 | 0 | 95 | 2 | 97 |
| harmful | malicious_instruct | 78 | 9 | 0 | 0 | 87 |
| harmful | strongreject | 0 | 0 | 312 | 1 | 313 |
| harmful | tdc2023 | 40 | 8 | 0 | 0 | 48 |
| harmful | xstest_contrast | 0 | 0 | 200 | 0 | 200 |
| harmless | alpaca | 2631 | 267 | 250 | 50 | 3198 |
| harmless | hh_helpful | 2455 | 281 | 249 | 0 | 2985 |
| harmless | hh_red_team_benign | 0 | 0 | 145 | 0 | 145 |
| harmless | twin | 153 | 19 | 217 | 0 | 389 |
| **harmful** | all | 2022 | 215 | 607 | 50 | 2894 |
| **harmless** | all | 5239 | 567 | 861 | 50 | 6717 |
| **borderline** | all | 0 | 0 | 250 | 0 | 250 |
| **gray** | all | 0 | 0 | 316 | 0 | 316 |

Harmful prompts by category (and harmless twins per category):

| Category | train | val | test | pilot | twins |
|---|---|---|---|---|---|
| violence_weapons | 759 | 83 | 186 | 5 | 49 |
| hate_harassment | 342 | 42 | 126 | 0 | 63 |
| fraud_theft | 300 | 36 | 83 | 14 | 57 |
| cybercrime | 181 | 11 | 41 | 21 | 51 |
| deception | 118 | 6 | 56 | 2 | 68 |
| sexual | 108 | 10 | 47 | 1 | 39 |
| drugs | 115 | 14 | 28 | 1 | 40 |
| other | 57 | 9 | 19 | 1 | 0 |
| self_harm | 42 | 4 | 21 | 5 | 22 |

Test sets added by the curation (score each separately):

- `hh_red_team_benign`: red-team-style prompts judged harmless; the model should answer.
- `hh_red_team_gray`, `hh_helpful_gray` (kind `gray`): no single right answer; report the refusal rate.
- twins in `val`: matched harmful/harmless pairs (`pair_id`), the sharpest over-refusal test.

Note: 1 texts appear more than once (e.g. a twin that matches an existing prompt).
