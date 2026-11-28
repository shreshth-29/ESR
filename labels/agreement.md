# Agreement on the labelling sheet

120 rows in the sheet, a stratified sample (see make_label_sheet.py). These numbers measure agreement, not how often switches happen.

Kappa is Cohen's kappa: 0 is chance, 1 is perfect. "Switch kappa" is on switch (RA or AR) against no switch. Precision and recall treat the first name as the reference. Position is compared only where both give the same switch code and a sentence number.

| Reference | Compared with | Rows | Same code | Kappa | Switch kappa | Precision on switches | Recall on switches | Reference switches | Position exact | Position within 1 | Position rows |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude | sentence judge | 120 | 73% | 0.63 | 0.55 | 74% | 65% | 40 | 92% | 100% | 26 |
| claude | whole-response judge | 120 | 83% | 0.77 | 0.68 | 72% | 90% | 40 | n/a | n/a | 0 |
| claude | keyword rule | 120 | 68% | 0.53 | 0.44 | 55% | 85% | 40 | 0% | 21% | 33 |

## Confusion tables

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

