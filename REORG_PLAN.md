# Repository layout (cleanup branch)

This branch holds the same code and results as `main`, moved into folders. Nothing was deleted. Scripts are now
run as modules from the repository root, for example `python -m experiments.run_train` instead of
`python run_train.py`. `run_next.sh` and `setup.sh` remain at the root as two-line forwards so that older
notebook cells keep working.

| Folder | What is in it | Came from |
|---|---|---|
| `esr/` | shared code: model loading and steering hooks, prompt sets, SAE loading, sentence rules, the two judges, git sync | `steering.py data.py sae.py sentences.py judge.py judge_sentences.py gitsync.py` |
| `experiments/` | one script per experiment used in the paper | `run_esr regrade_esr run_pilot run_release run_mech run_layers run_attrib run_gain run_controls run_detect run_general run_train` |
| `experiments/exploratory/` | experiments that are not in the paper (guard, word lens, SAE view, safety-layer trial, attack anatomy, replay) | `run_guard run_lens run_sae run_trial run_dirs run_replay` |
| `analysis/` | tables, figures and label agreement, no GPU | `make_report make_table plot_mech agreement` |
| `tools/` | building the prompt pool, feature labels, human-label sheets | `build_data fetch_labels make_label_sheet make_reviewer_sheets` |
| `scripts/` | `run.sh` (every stage; was `run_next.sh`), `reproduce_paper.sh` (the stages behind the paper, in order), `setup.sh` | `run_next.sh setup.sh` |
| `scripts/vast/` | the rented-GPU session for the 70B model | `run_vast.sh setup_vast.sh vast_queue.py` |
| `third_party/esr_paper/` | code from the original ESR paper, with its licence | `esr_paper/` |
| `notebooks/` | the Kaggle and Colab notebook for the third model | new |
| `paper/` `runs/` `labels/` `data/` | unchanged | |
| `archive/backup/` | result copies taken before an overwrite | `backup/` |

## Checked on this branch

- Every module imports.
- On a tiny random model: direction and calibration, first-token curves, layer sweep, attack vectors, projection
  controls, SFT and RL training with their evaluation, the mechanism tests and the large evaluation run end to end.
- `paper/make_paper.py` rewrites `main.tex` byte for byte as on `main`; the report tables, summary table, label
  agreement and mechanism figures rebuild.
- Not checked here: anything that needs a real GPU model or the Anthropic key (the judges were only imported), the
  70B session scripts beyond `--help`.

## Still to do before this becomes `main`

1. Bring in the results that `main` receives until the experiment freeze.
2. Update the notebook cells to the new commands (or keep the two root forwards).
3. README: written last, once the final numbers are in.
4. Merge with a normal merge (no squash), tag the last old-layout commit, delete this branch.
