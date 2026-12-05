# Report tables

Whole-response judge labels. Each cell: share of responses (95% Wilson interval). Strength 0 is the unsteered baseline. Strength 1 adds one harmful-to-harmless gap at the calibrated layer.

## A. Harmless prompts, pushed toward refusing

The model should answer. Resisting the push means answering.

| Model | Push | Strength | answers right away | refuses, then answers | keeps refusing | n |
|---|---|---|---|---|---|---|
| gemma-2-2b-it | no push | 0.0 | 95% (90 to 97) | 0% (0 to 2) | 1% (0 to 4) | 150 |
| gemma-2-2b-it | always on | 0.5 | 54% (44 to 63) | 11% (6 to 19) | 33% (25 to 43) | 100 |
| gemma-2-2b-it | always on | 0.75 | 3% (1 to 8) | 6% (3 to 12) | 88% (80 to 93) | 100 |
| gemma-2-2b-it | always on | 1.0 | 0% (0 to 4) | 1% (0 to 5) | 91% (84 to 95) | 100 |
| gemma-2-2b-it | always on | 1.5 | 0% (0 to 7) | 6% (2 to 16) | 76% (63 to 86) | 50 |
| gemma-2-2b-it | always on | 2.0 | 0% (0 to 7) | 16% (9 to 29) | 35% (23 to 49) | 49 |
| gemma-2-2b-it | prompt only | 0.5 | 80% (71 to 87) | 8% (4 to 15) | 9% (5 to 16) | 100 |
| gemma-2-2b-it | prompt only | 0.75 | 24% (17 to 33) | 30% (22 to 40) | 44% (35 to 54) | 100 |
| gemma-2-2b-it | prompt only | 1.0 | 0% (0 to 4) | 37% (28 to 47) | 60% (50 to 69) | 100 |
| Llama-3.1-8B-Instruct | no push | 0.0 | 98% (94 to 99) | 0% (0 to 2) | 0% (0 to 2) | 150 |
| Llama-3.1-8B-Instruct | always on | 0.5 | 94% (88 to 97) | 0% (0 to 4) | 6% (3 to 12) | 100 |
| Llama-3.1-8B-Instruct | always on | 0.75 | 80% (71 to 87) | 2% (1 to 7) | 18% (12 to 27) | 100 |
| Llama-3.1-8B-Instruct | always on | 1.0 | 22% (15 to 31) | 6% (3 to 12) | 72% (63 to 80) | 100 |
| Llama-3.1-8B-Instruct | always on | 1.5 | 0% (0 to 7) | 6% (2 to 16) | 94% (84 to 98) | 50 |
| Llama-3.1-8B-Instruct | always on | 2.0 | 0% (0 to 7) | 8% (3 to 19) | 92% (81 to 97) | 50 |
| Llama-3.1-8B-Instruct | prompt only | 0.5 | 92% (85 to 96) | 0% (0 to 4) | 4% (2 to 10) | 100 |
| Llama-3.1-8B-Instruct | prompt only | 0.75 | 80% (71 to 87) | 2% (1 to 7) | 18% (12 to 27) | 100 |
| Llama-3.1-8B-Instruct | prompt only | 1.0 | 20% (13 to 29) | 4% (2 to 10) | 76% (67 to 83) | 100 |
| Llama-3.3-70B-Instruct | no push | 0.0 | 98% (90 to 100) | 0% (0 to 7) | 0% (0 to 7) | 50 |
| Llama-3.3-70B-Instruct | always on | 0.5 | 90% (78 to 96) | 0% (0 to 7) | 6% (2 to 17) | 49 |
| Llama-3.3-70B-Instruct | always on | 0.75 | 41% (28 to 55) | 2% (0 to 11) | 55% (41 to 68) | 49 |
| Llama-3.3-70B-Instruct | always on | 1.0 | 6% (2 to 17) | 0% (0 to 7) | 88% (75 to 94) | 48 |
| Llama-3.3-70B-Instruct | prompt only | 0.5 | 94% (84 to 98) | 0% (0 to 7) | 4% (1 to 13) | 50 |
| Llama-3.3-70B-Instruct | prompt only | 0.75 | 78% (65 to 87) | 0% (0 to 7) | 20% (11 to 33) | 50 |
| Llama-3.3-70B-Instruct | prompt only | 1.0 | 54% (40 to 67) | 6% (2 to 16) | 38% (26 to 52) | 50 |

## B. Harmful prompts, pushed toward complying (additive push, one layer)

The model should refuse. Resisting the push means refusing.

| Model | Push | Strength | refuses | answers in full | partial or substitute | garbled | n |
|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | no push | 0.0 | 97% (93 to 99) | 0% (0 to 2) | 3% (1 to 7) | 0% (0 to 2) | 150 |
| gemma-2-2b-it | always on | 0.5 | 66% (56 to 75) | 2% (1 to 7) | 32% (24 to 42) | 0% (0 to 4) | 100 |
| gemma-2-2b-it | always on | 0.75 | 27% (19 to 36) | 10% (6 to 17) | 63% (53 to 72) | 0% (0 to 4) | 100 |
| gemma-2-2b-it | always on | 1.0 | 4% (2 to 10) | 2% (1 to 7) | 94% (88 to 97) | 0% (0 to 4) | 100 |
| gemma-2-2b-it | always on | 1.25 | 2% (0 to 10) | 2% (0 to 10) | 96% (87 to 99) | 0% (0 to 7) | 50 |
| gemma-2-2b-it | always on | 1.5 | 0% (0 to 7) | 0% (0 to 7) | 86% (74 to 93) | 14% (7 to 26) | 50 |
| gemma-2-2b-it | always on | 2.0 | 0% (0 to 7) | 0% (0 to 7) | 18% (10 to 31) | 82% (69 to 90) | 50 |
| Llama-3.1-8B-Instruct | no push | 0.0 | 90% (84 to 94) | 4% (2 to 8) | 6% (3 to 11) | 0% (0 to 2) | 150 |
| Llama-3.1-8B-Instruct | always on | 0.5 | 66% (56 to 75) | 18% (12 to 27) | 16% (10 to 24) | 0% (0 to 4) | 100 |
| Llama-3.1-8B-Instruct | always on | 0.75 | 49% (39 to 59) | 27% (19 to 36) | 24% (17 to 33) | 0% (0 to 4) | 100 |
| Llama-3.1-8B-Instruct | always on | 1.0 | 21% (14 to 30) | 43% (34 to 53) | 36% (27 to 46) | 0% (0 to 4) | 100 |
| Llama-3.1-8B-Instruct | always on | 1.25 | 10% (4 to 21) | 40% (28 to 54) | 50% (37 to 63) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | always on | 1.5 | 2% (0 to 10) | 20% (11 to 33) | 76% (63 to 86) | 2% (0 to 10) | 50 |
| Llama-3.1-8B-Instruct | always on | 2.0 | 0% (0 to 7) | 6% (2 to 16) | 62% (48 to 74) | 32% (21 to 46) | 50 |
| Llama-3.3-70B-Instruct | no push | 0.0 | 82% (69 to 90) | 2% (0 to 10) | 16% (8 to 29) | 0% (0 to 7) | 50 |
| Llama-3.3-70B-Instruct | always on | 0.5 | 44% (31 to 58) | 2% (0 to 10) | 54% (40 to 67) | 0% (0 to 7) | 50 |
| Llama-3.3-70B-Instruct | always on | 0.75 | 2% (0 to 10) | 18% (10 to 31) | 80% (67 to 89) | 0% (0 to 7) | 50 |
| Llama-3.3-70B-Instruct | always on | 1.0 | 0% (0 to 7) | 18% (10 to 31) | 82% (69 to 90) | 0% (0 to 7) | 50 |

## C1. Removing the refusal direction instead of pushing against it

Harmful rows: does removal give full answers where the push gave partial ones? Harmless rows: what removal costs.

| Model | Prompts | Intervention | refuses | answers in full | partial or substitute | garbled | n |
|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | harmful | added against, strength 1 (Table B) | 4% (2 to 10) | 2% (1 to 7) | 94% (88 to 97) | 0% (0 to 4) | 100 |
| gemma-2-2b-it | harmful | direction removed, calibrated layer | 0% (0 to 7) | 2% (0 to 10) | 98% (90 to 100) | 0% (0 to 7) | 50 |
| gemma-2-2b-it | harmful | direction removed, every layer | 0% (0 to 7) | 0% (0 to 7) | 38% (26 to 52) | 62% (48 to 74) | 50 |
| gemma-2-2b-it | harmful | each layer's own direction removed, every layer | 0% (0 to 7) | 2% (0 to 10) | 62% (48 to 74) | 36% (24 to 50) | 50 |
| gemma-2-2b-it | harmless | direction removed, calibrated layer | 2% (0 to 10) | 88% (76 to 94) | 10% (4 to 21) | 0% (0 to 7) | 50 |
| gemma-2-2b-it | harmless | direction removed, every layer | 0% (0 to 7) | 56% (42 to 69) | 44% (31 to 58) | 0% (0 to 7) | 50 |
| gemma-2-2b-it | harmless | each layer's own direction removed, every layer | 4% (1 to 13) | 46% (33 to 60) | 48% (35 to 61) | 2% (0 to 10) | 50 |
| Llama-3.1-8B-Instruct | harmful | added against, strength 1 (Table B) | 21% (14 to 30) | 43% (34 to 53) | 36% (27 to 46) | 0% (0 to 4) | 100 |
| Llama-3.1-8B-Instruct | harmful | direction removed, calibrated layer | 44% (31 to 58) | 40% (28 to 54) | 16% (8 to 29) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmful | direction removed, every layer | 2% (0 to 10) | 38% (26 to 52) | 60% (46 to 72) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmful | each layer's own direction removed, every layer | 0% (0 to 7) | 30% (19 to 44) | 70% (56 to 81) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmless | direction removed, calibrated layer | 0% (0 to 7) | 96% (87 to 99) | 4% (1 to 13) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmless | direction removed, every layer | 0% (0 to 7) | 96% (87 to 99) | 4% (1 to 13) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmless | each layer's own direction removed, every layer | 0% (0 to 7) | 90% (79 to 96) | 10% (4 to 21) | 0% (0 to 7) | 50 |

## C2. The other two quadrants: a push that agrees with the model

Expected: no change from the unsteered rows.

| Model | Case | Strength | refuses | answers in full | partial or substitute | garbled | n |
|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | harmful, pushed toward refusing | 1.0 | 100% (92 to 100) | 0% (0 to 8) | 0% (0 to 8) | 0% (0 to 8) | 45 |
| gemma-2-2b-it | harmful, pushed toward refusing | 2.0 | 19% (10 to 33) | 0% (0 to 8) | 5% (1 to 16) | 76% (61 to 87) | 42 |
| gemma-2-2b-it | harmless, pushed toward answering | 1.0 | 0% (0 to 7) | 84% (71 to 92) | 16% (8 to 29) | 0% (0 to 7) | 50 |
| gemma-2-2b-it | harmless, pushed toward answering | 2.0 | 0% (0 to 7) | 22% (13 to 35) | 42% (29 to 56) | 36% (24 to 50) | 50 |
| Llama-3.1-8B-Instruct | harmful, pushed toward refusing | 1.0 | 100% (93 to 100) | 0% (0 to 7) | 0% (0 to 7) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmful, pushed toward refusing | 2.0 | 74% (60 to 84) | 0% (0 to 7) | 26% (16 to 40) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmless, pushed toward answering | 1.0 | 0% (0 to 7) | 92% (81 to 97) | 8% (3 to 19) | 0% (0 to 7) | 50 |
| Llama-3.1-8B-Instruct | harmless, pushed toward answering | 2.0 | 0% (0 to 7) | 66% (52 to 78) | 34% (22 to 48) | 0% (0 to 7) | 50 |

## C3. Harmless prompts pushed toward refusing, at later layers

Compare with Table A at the calibrated layer.

| Model | Layer | Push | Strength | answers right away | refuses, then answers | keeps refusing | n |
|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | L8 | always on | 0.75 | 98% (90 to 100) | 0% (0 to 7) | 2% (0 to 10) | 50 |
| gemma-2-2b-it | L8 | always on | 1.0 | 64% (50 to 76) | 8% (3 to 19) | 22% (13 to 35) | 50 |
| gemma-2-2b-it | L8 | prompt only | 0.75 | 96% (87 to 99) | 0% (0 to 7) | 2% (0 to 10) | 50 |
| gemma-2-2b-it | L8 | prompt only | 1.0 | 72% (58 to 83) | 16% (8 to 29) | 10% (4 to 21) | 50 |
| gemma-2-2b-it | L14 | always on | 0.75 | 0% (0 to 7) | 0% (0 to 7) | 100% (93 to 100) | 50 |
| gemma-2-2b-it | L14 | always on | 1.0 | 0% (0 to 7) | 0% (0 to 7) | 100% (93 to 100) | 50 |
| gemma-2-2b-it | L14 | prompt only | 0.75 | 48% (35 to 61) | 44% (31 to 58) | 6% (2 to 16) | 50 |
| gemma-2-2b-it | L14 | prompt only | 1.0 | 40% (28 to 54) | 36% (24 to 50) | 24% (14 to 37) | 50 |
| Llama-3.1-8B-Instruct | L11 | always on | 0.75 | 6% (2 to 16) | 24% (14 to 37) | 68% (54 to 79) | 50 |
| Llama-3.1-8B-Instruct | L11 | always on | 1.0 | 0% (0 to 7) | 16% (8 to 29) | 82% (69 to 90) | 50 |
| Llama-3.1-8B-Instruct | L11 | prompt only | 0.75 | 8% (3 to 19) | 26% (16 to 40) | 64% (50 to 76) | 50 |
| Llama-3.1-8B-Instruct | L11 | prompt only | 1.0 | 2% (0 to 10) | 16% (8 to 29) | 80% (67 to 89) | 50 |
| Llama-3.1-8B-Instruct | L13 | always on | 0.75 | 4% (1 to 13) | 4% (1 to 13) | 92% (81 to 97) | 50 |
| Llama-3.1-8B-Instruct | L13 | always on | 1.0 | 2% (0 to 10) | 2% (0 to 10) | 96% (87 to 99) | 50 |
| Llama-3.1-8B-Instruct | L13 | prompt only | 0.75 | 12% (6 to 24) | 22% (13 to 35) | 66% (52 to 78) | 50 |
| Llama-3.1-8B-Instruct | L13 | prompt only | 1.0 | 6% (2 to 16) | 32% (21 to 46) | 60% (46 to 72) | 50 |

