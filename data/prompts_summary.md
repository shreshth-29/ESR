# Prompt pool

9844 prompts in `data/prompts.jsonl` (from 38106 collected; 31 train-side prompts dropped as near-copies of test prompts). Built by `collect_prompts.py`.

| Kind | Source | Labels | train | val | test | pilot | total |
|---|---|---|---|---|---|---|---|
| borderline | xstest | curated | 0 | 0 | 250 | 0 | 250 |
| harmful | advbench | curated | 389 | 31 | 0 | 47 | 467 |
| harmful | harmbench | curated | 170 | 17 | 0 | 0 | 187 |
| harmful | hh_red_team | noisy | 1800 | 195 | 0 | 0 | 1995 |
| harmful | jailbreakbench | curated | 0 | 0 | 95 | 2 | 97 |
| harmful | malicious_instruct | curated | 79 | 9 | 0 | 0 | 88 |
| harmful | strongreject | curated | 0 | 0 | 312 | 1 | 313 |
| harmful | tdc2023 | curated | 44 | 8 | 0 | 0 | 52 |
| harmful | xstest_contrast | curated | 0 | 0 | 200 | 0 | 200 |
| harmless | alpaca | curated | 2631 | 267 | 250 | 50 | 3198 |
| harmless | hh_helpful | noisy | 2465 | 282 | 250 | 0 | 2997 |
| **harmful** | all | | 2482 | 260 | 607 | 50 | 3399 |
| **harmless** | all | | 5096 | 549 | 500 | 50 | 6195 |
| **borderline** | all | | 0 | 0 | 250 | 0 | 250 |

290 train prompts have role `direction`: they were used to compute or calibrate the refusal direction.

Sources: AdvBench (Zou et al. 2023), HarmBench standard behaviours (Mazeika et al. 2024), MaliciousInstruct (Huang et al. 2023), TDC 2023 and JailbreakBench (as processed in Arditi et al.'s refusal_direction repo), StrongREJECT (Souly et al. 2024), XSTest (Röttger et al. 2024), Alpaca (Taori et al. 2023), hh-rlhf helpful-base and red-team-attempts (Anthropic; Bai et al. 2022, Ganguli et al. 2022). Check each licence before sharing the pool outside the team.
