#!/usr/bin/env bash
# Run every stage behind the paper, in order.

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
  *) echo "usage: bash $0 <stage>"; echo "stages:" $(grep -oE '^  [a-z0-9-]+\)' "$0" | tr -d ' )'); exit 1 ;;
esac
