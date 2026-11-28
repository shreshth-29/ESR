#!/usr/bin/env bash
# The next round of experiments, one stage per command. Results are pushed to runs/ as they finish.
#
#   bash run_next.sh mech      # GPU, forward passes only: damping curve + first-token decision, Gemma-2B and Llama-8B
#   bash run_next.sh attrib    # GPU, forward passes only: which components pull a small push back (needs mech first)
#   bash run_next.sh probe     # GPU, 700 generations per model: rerun the key release conditions with per-token readings
#   bash run_next.sh probe-judge  # no GPU:     label probe runs that were generated on a machine without the Anthropic key
#   bash run_next.sh labels    # no GPU:        sentence-level judge on every release run
#   bash run_next.sh regrade   # no GPU:        grade again the 70B reproduction trials the judge refused
#   bash run_next.sh all       # everything above, GPU stages first
#
# mech needs HF_TOKEN. labels, regrade and probe-judge need ANTHROPIC_API_KEY.
# probe needs HF_TOKEN; without ANTHROPIC_API_KEY it generates and pushes, and skips the labelling.
# Models can be overridden:  MODELS="google/gemma-2-2b-it" bash run_next.sh mech
set -uo pipefail
cd "$(dirname "$0")"

MODELS=${MODELS:-"google/gemma-2-2b-it meta-llama/Llama-3.1-8B-Instruct"}
stage=${1:-}

batch_for() { case "$1" in *gemma-2-2b*) echo 16 ;; *) echo 8 ;; esac; }
run_dir() { echo "runs/$(basename "$1")"; }

mech() {
  for m in $MODELS; do
    echo "== mech: $m"
    python run_mech.py --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! mech failed for $m"
  done
}

attrib() {
  for m in $MODELS; do
    echo "== attrib: $m"
    python run_attrib.py --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! attrib failed for $m"
  done
}

probe() {
  # Unsteered, always-on and prompt-only at three strengths, with the refusal reading saved for every token.
  for m in $MODELS; do
    echo "== probe: $m"
    python run_release.py --model "$m" --batch-size "$(batch_for "$m")" --probe --out-name release_probe \
      --grid 0.5 0.75 1.0 --release 0 --release-strengths 0.5 0.75 1.0 --meta-strengths --push || { echo "!! probe run failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: generations are pushed, label them elsewhere with: bash run_next.sh probe-judge"
      continue
    fi
    python judge.py --source release_probe --runs "$(run_dir "$m")" --push
    python judge_sentences.py --source release_probe --runs "$(run_dir "$m")" --push
  done
}

probe_judge() {
  # Labels every release_probe.jsonl in the repo, wherever it was generated. Skips what is already labelled.
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  python judge.py --source release_probe --push
  python judge_sentences.py --source release_probe --push
}

labels() {
  echo "== sentence judge on every release run"
  python judge_sentences.py --source release --push
}

regrade() {
  echo "== regrade the reproduction"
  python regrade_esr.py --push && python make_table.py
}

case "$stage" in
  mech) mech ;;
  attrib) attrib ;;
  probe) probe ;;
  probe-judge) probe_judge ;;
  labels) labels ;;
  regrade) regrade ;;
  all) mech; probe; labels; regrade ;;
  *) sed -n 2,15p "$0"; exit 1 ;;
esac
