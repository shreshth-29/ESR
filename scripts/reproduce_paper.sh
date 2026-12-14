#!/usr/bin/env bash
# The stages behind the paper, in the order they were run. Each part calls scripts/run.sh, which holds the
# details (batch sizes, resuming, pushing results to runs/). Everything on a GPU needs HF_TOKEN; only the
# judge needs ANTHROPIC_API_KEY.
#
#   bash scripts/reproduce_paper.sh baseline     # Results 1 to 4: direction, calibration, first-token curves, layer sweep,
#                                                # prompt-only pushes, projection controls, which components amplify the push
#   bash scripts/reproduce_paper.sh train        # Result 5: SFT and RL (GRPO) against the push, with the full evaluation
#   bash scripts/reproduce_paper.sh mechanism    # Analysis: strength curves, layer by position map, causal and location tests
#   bash scripts/reproduce_paper.sh large-eval   # Appendix: the evaluation on 200 prompts per set
#   bash scripts/reproduce_paper.sh judge        # no GPU: label every response with the judge
#   bash scripts/reproduce_paper.sh paper        # no GPU, no key: numbers, figures and the PDF
#
# Models, seeds and adapters are chosen with the same variables as scripts/run.sh, for example
#   MODELS="google/gemma-2-2b-it" SEEDS="0 1 2 3" bash scripts/reproduce_paper.sh train
#   TAGS="imitate_s4 rl_s4" CKPT_REPO=user/esr-ckpt bash scripts/reproduce_paper.sh mechanism
# The reproduction of the original ESR experiment on Llama-3.3-70B needs a rented GPU: see scripts/vast/.
set -uo pipefail
cd "$(dirname "$0")/.."
run() { bash scripts/run.sh "$@"; }
case "${1:-}" in
  baseline)   run newmodel; run probe; run high; run controls; run attrib; run gain ;;
  train)      SEEDS="${SEEDS:-0 1}" run train-seeds ;;
  mechanism)  run train-extras; run train-mech ;;
  large-eval) run train-big ;;
  judge)      run probe-judge; run controls-judge; run labels; run train-judge ;;
  paper)      python paper/make_paper.py && (cd paper && latexmk -pdf -interaction=nonstopmode main.tex) ;;
  *) sed -n 2,18p "$0"; exit 1 ;;
esac
