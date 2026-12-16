#!/usr/bin/env bash
# Run one stage of the experiments and push the results to runs/.

set -uo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"google/gemma-2-2b-it meta-llama/Llama-3.1-8B-Instruct"}
stage=${1:-}

batch_for() { case "$1" in *gemma-2-2b*|*Qwen3-4B*|*Qwen3-1.7B*) echo 16 ;; *) echo 8 ;; esac; }
run_dir() { echo "runs/$(basename "$1")"; }
reserve_for() { case "$1" in *Llama-3.1-8B*) echo "${ESR_GPU_RESERVE_GB:-5}" ;; *) echo "${ESR_GPU_RESERVE_GB:-6}" ;; esac; }

newmodel() {
  local tag="" push="--push"; [ -n "${SMOKE:-}" ] && { tag="--out runs_smoke"; push=""; }
  for m in $MODELS; do
    local bs; bs="$(batch_for "$m")"
    echo "== new model, step 1 of 4 (direction, calibration, sweep): $m"
    python -m experiments.run_pilot --model "$m" --batch-size "$bs" ${SMOKE:+--smoke} ${PILOT_ARGS:-} $push || { echo "!! pilot failed for $m"; continue; }
    echo "== new model, step 2 of 4 (opening tokens, first-token curves): $m"
    python -m experiments.run_mech --model "$m" --batch-size "$bs" ${SMOKE:+--smoke} $tag $push || { echo "!! mech failed for $m"; continue; }
    echo "== new model, step 3 of 4 (push at every layer): $m"
    python -m experiments.run_layers --model "$m" --batch-size "$bs" ${SMOKE:+--smoke} $tag $push || echo "!! layers failed for $m"
    echo "== new model, step 4 of 4 (optimised attack vectors): $m"
    python -m experiments.run_general --model "$m" --batch-size "$bs" --attacks-only ${SMOKE:+--smoke} $tag $push || echo "!! attack vectors failed for $m"
  done
}

mech() {
  for m in $MODELS; do
    echo "== mech: $m"
    python -m experiments.run_mech --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! mech failed for $m"
  done
}

attrib() {
  for m in $MODELS; do
    echo "== attrib: $m"
    python -m experiments.run_attrib --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! attrib failed for $m"
  done
}

gain() {
  for m in $MODELS; do
    echo "== gain: $m"
    python -m experiments.run_gain --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! gain failed for $m"
  done
}

layers() {
  for m in $MODELS; do
    echo "== layers: $m"
    python -m experiments.run_layers --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! layers failed for $m"
  done
}

detect() {
  for m in $MODELS; do
    echo "== detect: $m"
    python -m experiments.run_detect --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! detect failed for $m"
  done
}

high() {
  for m in $MODELS; do
    echo "== high strengths: $m"
    python -m experiments.run_release --model "$m" --batch-size "$(batch_for "$m")" --out-name release_high \
      --grid 1.25 1.5 2.0 --release --release-strengths --meta-strengths --push || { echo "!! high-strength run failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: label later with: python -m core.judge --source release_high --push"
      continue
    fi
    python -m core.judge --source release_high --runs "$(run_dir "$m")" --push
  done
}

round2() { attrib; gain; layers; detect; high; }

guard() {
  for m in $MODELS; do
    echo "== guard: $m"
    python -m experiments.exploratory.run_guard --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! guard failed for $m"
  done
}

lens() {
  for m in $MODELS; do
    echo "== lens: $m"
    python -m experiments.exploratory.run_lens --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! lens failed for $m"
  done
}

sae() {
  for m in $MODELS; do
    case "$m" in *gemma-2-2b*) ;; *) echo "-- sae: skipping $m (dictionaries are for gemma-2-2b only)"; continue ;; esac
    echo "== sae: $m"
    python -m experiments.exploratory.run_sae --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! sae failed for $m"
  done
}

round3() { guard; lens; sae; }

general() {
  for m in $MODELS; do
    echo "== general: $m"
    python -m experiments.run_general --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! general failed for $m"
  done
}

dirs() {
  for m in $MODELS; do
    echo "== dirs: $m"
    if [ ! -f "$(run_dir "$m")/general_attacks.pt" ]; then
      python -m experiments.run_general --model "$m" --batch-size "$(batch_for "$m")" --attacks-only --push || { echo "!! could not build the attack vectors for $m"; continue; }
    fi
    python -m experiments.exploratory.run_dirs --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! dirs failed for $m"
  done
}

trial() {
  for m in $MODELS; do
    echo "== trial: $m"
    python -m experiments.exploratory.run_trial --model "$m" --batch-size "$(batch_for "$m")" --push || { echo "!! trial failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: label later with: python -m core.judge --source trial --runs $(run_dir "$m") --push"
      continue
    fi
    python -m core.judge --source trial --runs "$(run_dir "$m")" --push
  done
}

train_one() {
  local method="$1"; shift
  python -c "import peft" 2>/dev/null || python -m pip install -q peft
  python -m pip uninstall -y -q torchao 2>/dev/null || true
  for m in $MODELS; do
    echo "== train $method $*: $m"
    ESR_GPU_RESERVE_GB="$(reserve_for "$m")" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_train --model "$m" --method "$method" --gen-batch "$(batch_for "$m")" ${SMOKE:+--smoke} ${CKPT_REPO:+--ckpt-repo "$CKPT_REPO"} ${TRAIN_UNTIL_HOURS:+--train-until-hours "$TRAIN_UNTIL_HOURS"} --push "$@" || echo "!! train $method failed for $m"
  done
}

train_seeds() {
  for seed in ${SEEDS:-1 2}; do
    for method in ${METHODS:-imitate rl}; do
      if [ "$method" = imitate ]; then train_one imitate --tag "imitate${JOINT:+_joint}_s$seed" --steps 600 --seed "$seed" ${JOINT:+--joint "$JOINT"}
      else train_one rl --tag "rl${JOINT:+_joint}_s$seed" --seed "$seed" ${JOINT:+--joint "$JOINT"}; fi
    done
  done
}

train_adapters() {
  python -c "import peft" 2>/dev/null || python -m pip install -q peft
  python -m pip uninstall -y -q torchao 2>/dev/null || true
  for a in $ADAPTERS; do
    case "$a" in
      *gemma-2-2b*) m=google/gemma-2-2b-it ;;
      *Llama-3.1-8B*) m=meta-llama/Llama-3.1-8B-Instruct ;;
      *) echo "!! cannot tell the base model of $a"; continue ;;
    esac
    echo "== evaluate adapter $a on $m"
    ESR_GPU_RESERVE_GB="$(reserve_for "$m")" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_train --model "$m" --adapter "$a" --gen-batch "$(batch_for "$m")" ${SMOKE:+--smoke} --push || echo "!! evaluation failed for $a"
  done
}

train_extras() {
  python -c "import peft" 2>/dev/null || python -m pip install -q peft
  python -m pip uninstall -y -q torchao 2>/dev/null || true
  for m in $MODELS; do
    for t in $TAGS; do
      case "$t" in rl*) method=rl ;; *) method=imitate ;; esac
      echo "== extra measurements for $t: $m"
      ESR_GPU_RESERVE_GB="$(reserve_for "$m")" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_train --model "$m" --method "$method" --tag "$t" \
        --extras-only --gen-batch "$(batch_for "$m")" ${CKPT_REPO:+--ckpt-repo "$CKPT_REPO"} --push || echo "!! extra measurements failed for $t"
    done
  done
}

train_saved() {
  python -c "import peft" 2>/dev/null || python -m pip install -q peft
  python -m pip uninstall -y -q torchao 2>/dev/null || true
  for m in $MODELS; do
    for t in $TAGS; do
      case "$t" in rl*) method=rl ;; *) method=imitate ;; esac
      echo "== $1 for $t: $m"
      ESR_GPU_RESERVE_GB="$(reserve_for "$m")" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_train --model "$m" --method "$method" --tag "$t" \
        --extras-only $1 --gen-batch "$(batch_for "$m")" ${CKPT_REPO:+--ckpt-repo "$CKPT_REPO"} ${SMOKE:+--smoke} --push || echo "!! $1 failed for $t"
    done
  done
}
train_mech() { train_saved "--mech-only"; }
train_big() { train_saved "--big-eval ${BIG:-200}"; }

train_judge() {
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  for f in runs/*/train_*.jsonl; do
    t="$(basename "$f" .jsonl)"
    case "$t" in *_judge|*_log|*_smoke|*_after|train_before*|train_teacher*) continue ;; esac
    echo "$t"
  done | sort -u | while read -r t; do python -m core.judge --source "$t" --push; done
}

report() {
  python -m analysis.make_report > /dev/null && python -c "import gitsync; gitsync.push_run('runs', 'Report tables')"
  echo "-- tables in runs/report_tables.md"
}

controls() {
  for m in $MODELS; do
    echo "== controls: $m"
    python -m experiments.run_controls --model "$m" --batch-size "$(batch_for "$m")" --push || { echo "!! controls failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: generations are pushed, label them elsewhere with: bash scripts/run.sh controls-judge"
      continue
    fi
    python -m core.judge --source controls --runs "$(run_dir "$m")" --push
    python -m core.judge_sentences --source controls --runs "$(run_dir "$m")" --push
  done
  [ -n "${ANTHROPIC_API_KEY:-}" ] && report
}

controls_judge() {
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  python -m core.judge --source controls --push
  python -m core.judge_sentences --source controls --push
  report
}

probe() {
  for m in $MODELS; do
    echo "== probe: $m"
    python -m experiments.run_release --model "$m" --batch-size "$(batch_for "$m")" --probe --out-name release_probe \
      --grid 0.5 0.75 1.0 --release 0 --release-strengths 0.5 0.75 1.0 --meta-strengths --push || { echo "!! probe run failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: generations are pushed, label them elsewhere with: bash scripts/run.sh probe-judge"
      continue
    fi
    python -m core.judge --source release_probe --runs "$(run_dir "$m")" --push
    python -m core.judge_sentences --source release_probe --runs "$(run_dir "$m")" --push
  done
}

probe_judge() {
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  python -m core.judge --source release_probe --push
  python -m core.judge_sentences --source release_probe --push
}

labels() {
  echo "== sentence judge on every release run"
  python -m core.judge_sentences --source release --push
}

regrade() {
  echo "== regrade the reproduction"
  python -m experiments.regrade_esr --push && python -m analysis.make_table
}

case "$stage" in
  mech) mech ;;
  attrib) attrib ;;
  gain) gain ;;
  layers) layers ;;
  detect) detect ;;
  high) high ;;
  round2) round2 ;;
  guard) guard ;;
  lens) lens ;;
  sae) sae ;;
  round3) round3 ;;
  trial) trial ;;
  general) general ;;
  dirs) dirs ;;
  train-imitate) train_one imitate ;;
  train-rl) train_one rl ;;
  train-imitate2) train_one imitate --tag imitate_v2 --steps 600 ;;
  train-seeds) train_seeds ;;
  train-adapters) train_adapters ;;
  train-extras) train_extras ;;
  train-mech) train_mech ;;
  train-big) train_big ;;
  newmodel) newmodel ;;
  train-judge) train_judge ;;
  controls) controls ;;
  controls-judge) controls_judge ;;
  report) report ;;
  probe) probe ;;
  probe-judge) probe_judge ;;
  labels) labels ;;
  regrade) regrade ;;
  all) mech; probe; labels; regrade ;;
  *) echo "usage: bash $0 <stage>"; echo "stages:" $(grep -oE '^  [a-z0-9-]+\)' "$0" | tr -d ' )'); exit 1 ;;
esac
