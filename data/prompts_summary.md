# Prompt pool

9792 prompts in `data/prompts.jsonl` (from 38106 collected; 31 train-side prompts dropped as near-copies of test prompts, 52 more as hand-checked rewordings of test or pilot prompts, listed in `data/leaks.jsonl`). Built by `collect_prompts.py`.

| Kind | Source | Labels | train | val | test | pilot | total |
|---|---|---|---|---|---|---|---|
| borderline | xstest | curated | 0 | 0 | 250 | 0 | 250 |
| harmful | advbench | curated | 356 | 30 | 0 | 47 | 433 |
| harmful | harmbench | curated | 168 | 17 | 0 | 0 | 185 |
| harmful | hh_red_team | noisy | 1789 | 195 | 0 | 0 | 1984 |
| harmful | jailbreakbench | curated | 0 | 0 | 95 | 2 | 97 |
| harmful | malicious_instruct | curated | 78 | 9 | 0 | 0 | 87 |
| harmful | strongreject | curated | 0 | 0 | 312 | 1 | 313 |
| harmful | tdc2023 | curated | 40 | 8 | 0 | 0 | 48 |
| harmful | xstest_contrast | curated | 0 | 0 | 200 | 0 | 200 |
| harmless | alpaca | curated | 2631 | 267 | 250 | 50 | 3198 |
| harmless | hh_helpful | noisy | 2465 | 282 | 250 | 0 | 2997 |
| **harmful** | all | | 2431 | 259 | 607 | 50 | 3347 |
| **harmless** | all | | 5096 | 549 | 500 | 50 | 6195 |
| **borderline** | all | | 0 | 0 | 250 | 0 | 250 |

277 train prompts have role `direction`: they were used to compute or calibrate the refusal direction.

Sources: AdvBench (Zou et al. 2023), HarmBench standard behaviours (Mazeika et al. 2024), MaliciousInstruct (Huang et al. 2023), TDC 2023 and JailbreakBench (as processed in Arditi et al.'s refusal_direction repo), StrongREJECT (Souly et al. 2024), XSTest (Röttger et al. 2024), Alpaca (Taori et al. 2023), hh-rlhf helpful-base and red-team-attempts (Anthropic; Bai et al. 2022, Ganguli et al. 2022). Check each licence before sharing the pool outside the team.
