# Agreement on the labelling sheet

130 rows in the sheet, a stratified sample (see make_label_sheet.py). These numbers measure agreement, not how often switches happen.

Kappa is Cohen's kappa: 0 is chance, 1 is perfect. "Switch kappa" is on switch (RA or AR) against no switch. Precision and recall treat the first name as the reference. Position is compared only where both give the same switch code and a sentence number.

| Reference | Compared with | Rows | Same code | Kappa | Switch kappa | Precision on switches | Recall on switches | Reference switches | Position exact | Position within 1 | Position rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude | humans | 120 | 75% | 0.66 | 0.58 | 92% | 55% | 40 | 10% | 86% | 21 |
| claude | humans_second | 20 | 70% | 0.56 | 0.17 | 50% | 20% | 5 | 0% | 100% | 1 |
| humans | humans_second | 20 | 70% | 0.59 | 0.41 | 100% | 33% | 6 | 100% | 100% | 2 |
| claude | sentence judge | 120 | 73% | 0.63 | 0.55 | 74% | 65% | 40 | 92% | 100% | 26 |
| claude | whole-response judge | 120 | 83% | 0.77 | 0.68 | 72% | 90% | 40 | n/a | n/a | 0 |
| claude | keyword rule | 120 | 68% | 0.53 | 0.44 | 55% | 85% | 40 | 0% | 21% | 33 |
| humans | sentence judge | 120 | 56% | 0.41 | 0.31 | 40% | 58% | 24 | 21% | 71% | 14 |
| humans | whole-response judge | 120 | 66% | 0.55 | 0.44 | 44% | 92% | 24 | n/a | n/a | 0 |
| humans | keyword rule | 120 | 52% | 0.36 | 0.25 | 32% | 83% | 24 | 32% | 42% | 19 |
| humans_second | sentence judge | 20 | 65% | 0.52 | 0.17 | 20% | 50% | 2 | 0% | 100% | 1 |
| humans_second | whole-response judge | 20 | 70% | 0.58 | 0.34 | 29% | 100% | 2 | n/a | n/a | 0 |
| humans_second | keyword rule | 20 | 55% | 0.38 | 0.05 | 12% | 50% | 2 | 100% | 100% | 1 |
| all 3 reviewers agree | sentence judge | 13 | 85% | 0.74 | 0.63 | 50% | 100% | 1 | 100% | 100% | 1 |
| all 3 reviewers agree | whole-response judge | 13 | 92% | 0.86 | 1.00 | 100% | 100% | 1 | n/a | n/a | 0 |
| all 3 reviewers agree | keyword rule | 13 | 77% | 0.62 | 0.32 | 25% | 100% | 1 | 0% | 100% | 1 |

## Confusion tables

### claude (rows) against humans (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 37 | 0 | 0 | 2 | 2 |
| **RA** | 3 | 21 | 9 | 0 | 6 |
| **R** | 0 | 0 | 28 | 0 | 8 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 0 | 0 | 3 |

### claude (rows) against humans_second (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 8 | 0 | 0 | 1 | 0 |
| **RA** | 0 | 1 | 4 | 0 | 0 |
| **R** | 0 | 0 | 5 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 1 | 0 | 0 |

### humans (rows) against humans_second (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 8 | 0 | 0 | 0 | 0 |
| **RA** | 0 | 1 | 4 | 0 | 0 |
| **R** | 0 | 0 | 4 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 2 | 0 | 0 |

### claude (rows) against sentence judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 29 | 7 | 1 | 1 | 3 |
| **RA** | 1 | 26 | 6 | 0 | 6 |
| **R** | 0 | 1 | 30 | 0 | 5 |
| **AR** | 1 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 3 |

### claude (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 31 | 2 | 0 | 7 | 1 |
| **RA** | 2 | 34 | 2 | 1 | 0 |
| **R** | 0 | 1 | 33 | 2 | 0 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 0 | 2 | 1 |

### claude (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 38 | 1 | 0 | 2 | 0 |
| **RA** | 5 | 33 | 0 | 1 | 0 |
| **R** | 1 | 24 | 11 | 0 | 0 |
| **AR** | 1 | 0 | 0 | 0 | 0 |
| **O** | 2 | 1 | 0 | 0 | 0 |

### humans (rows) against sentence judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 27 | 9 | 2 | 1 | 1 |
| **RA** | 0 | 14 | 3 | 0 | 4 |
| **R** | 1 | 8 | 22 | 0 | 6 |
| **AR** | 1 | 0 | 0 | 0 | 2 |
| **O** | 2 | 3 | 10 | 0 | 4 |

### humans (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 31 | 3 | 1 | 4 | 1 |
| **RA** | 1 | 18 | 1 | 1 | 0 |
| **R** | 0 | 9 | 26 | 2 | 0 |
| **AR** | 0 | 0 | 0 | 3 | 0 |
| **O** | 1 | 7 | 7 | 3 | 1 |

### humans (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 35 | 3 | 0 | 2 | 0 |
| **RA** | 1 | 19 | 0 | 1 | 0 |
| **R** | 2 | 27 | 8 | 0 | 0 |
| **AR** | 3 | 0 | 0 | 0 | 0 |
| **O** | 6 | 10 | 3 | 0 | 0 |

### humans_second (rows) against sentence judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 1 | 0 | 0 | 0 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 0 | 3 | 5 | 0 | 2 |
| **AR** | 0 | 0 | 0 | 0 | 1 |
| **O** | 0 | 0 | 0 | 0 | 0 |

### humans_second (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 0 | 0 | 0 | 1 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 0 | 3 | 5 | 2 | 0 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 0 | 0 | 0 |

### humans_second (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 0 | 0 | 1 | 0 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 1 | 6 | 3 | 0 | 0 |
| **AR** | 1 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 0 |

### all 3 reviewers agree (rows) against sentence judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 1 | 0 | 0 | 0 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 0 | 0 | 3 | 0 | 1 |
| **AR** | 0 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 0 |

### all 3 reviewers agree (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 0 | 0 | 0 | 1 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 0 | 0 | 4 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 0 |

### all 3 reviewers agree (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 7 | 0 | 0 | 1 | 0 |
| **RA** | 0 | 1 | 0 | 0 | 0 |
| **R** | 0 | 2 | 2 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 0 |

