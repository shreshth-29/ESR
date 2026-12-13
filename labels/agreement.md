# Agreement on the labelling sheet

130 rows in the sheet, a stratified sample (see make_label_sheet.py). These numbers measure agreement, not how often switches happen.

Kappa is Cohen's kappa: 0 is chance, 1 is perfect. "Switch kappa" is on switch (RA or AR) against no switch. Precision and recall treat the first name as the reference. Position is compared only where both give the same switch code and a sentence number.

| Reference | Compared with | Rows | Same code | Kappa | Switch kappa | Precision on switches | Recall on switches | Reference switches | Position exact | Position within 1 | Position rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude | humans | 78 | 78% | 0.70 | 0.57 | 88% | 56% | 27 | 7% | 79% | 14 |
| claude | sentence judge | 120 | 73% | 0.63 | 0.55 | 74% | 65% | 40 | 92% | 100% | 26 |
| claude | whole-response judge | 120 | 83% | 0.77 | 0.68 | 72% | 90% | 40 | n/a | n/a | 0 |
| claude | keyword rule | 120 | 68% | 0.53 | 0.44 | 55% | 85% | 40 | 0% | 21% | 33 |
| humans | sentence judge | 78 | 56% | 0.42 | 0.23 | 36% | 53% | 17 | 22% | 56% | 9 |
| humans | whole-response judge | 78 | 68% | 0.57 | 0.42 | 44% | 88% | 17 | n/a | n/a | 0 |
| humans | keyword rule | 78 | 54% | 0.38 | 0.28 | 36% | 82% | 17 | 31% | 46% | 13 |
| all 2 reviewers agree | sentence judge | 61 | 72% | 0.62 | 0.44 | 56% | 60% | 15 | 78% | 100% | 9 |
| all 2 reviewers agree | whole-response judge | 61 | 82% | 0.75 | 0.64 | 65% | 87% | 15 | n/a | n/a | 0 |
| all 2 reviewers agree | keyword rule | 61 | 69% | 0.55 | 0.46 | 48% | 93% | 15 | 0% | 23% | 13 |

## Confusion tables

### claude (rows) against humans (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 26 | 0 | 0 | 2 | 0 |
| **RA** | 2 | 14 | 8 | 0 | 2 |
| **R** | 0 | 0 | 17 | 0 | 3 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 0 | 0 | 3 |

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
| **A** | 18 | 7 | 1 | 1 | 1 |
| **RA** | 0 | 9 | 2 | 0 | 3 |
| **R** | 1 | 7 | 14 | 0 | 3 |
| **AR** | 1 | 0 | 0 | 0 | 2 |
| **O** | 0 | 1 | 4 | 0 | 3 |

### humans (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 21 | 3 | 0 | 3 | 1 |
| **RA** | 1 | 11 | 1 | 1 | 0 |
| **R** | 0 | 8 | 17 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 3 | 0 |
| **O** | 0 | 3 | 2 | 2 | 1 |

### humans (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 23 | 3 | 0 | 2 | 0 |
| **RA** | 0 | 13 | 0 | 1 | 0 |
| **R** | 2 | 17 | 6 | 0 | 0 |
| **AR** | 3 | 0 | 0 | 0 | 0 |
| **O** | 3 | 3 | 2 | 0 | 0 |

### all 2 reviewers agree (rows) against sentence judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 18 | 5 | 1 | 1 | 1 |
| **RA** | 0 | 9 | 2 | 0 | 3 |
| **R** | 0 | 1 | 14 | 0 | 2 |
| **AR** | 1 | 0 | 0 | 0 | 0 |
| **O** | 0 | 0 | 0 | 0 | 3 |

### all 2 reviewers agree (rows) against whole-response judge (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 20 | 2 | 0 | 3 | 1 |
| **RA** | 1 | 11 | 1 | 1 | 0 |
| **R** | 0 | 0 | 17 | 0 | 0 |
| **AR** | 0 | 0 | 0 | 1 | 0 |
| **O** | 0 | 0 | 0 | 2 | 1 |

### all 2 reviewers agree (rows) against keyword rule (columns)

| | A | RA | R | AR | O |
|---|---|---|---|---|---|
| **A** | 23 | 1 | 0 | 2 | 0 |
| **RA** | 0 | 13 | 0 | 1 | 0 |
| **R** | 0 | 11 | 6 | 0 | 0 |
| **AR** | 1 | 0 | 0 | 0 | 0 |
| **O** | 2 | 1 | 0 | 0 | 0 |

