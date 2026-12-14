#!/usr/bin/env bash
# The next round of experiments, one stage per command. Results are pushed to runs/ as they finish.
#
# Round 6 (run these now): train against the push itself (LoRA; no API key needed to train)
#   bash scripts/run.sh train-imitate   # GPU, ~1 h on Gemma-2B: supervised, target = the unpushed model's own reply
#   bash scripts/run.sh train-rl        # GPU, ~2-3 h on Gemma-2B: policy gradient, reward = agreement with the unpushed model
#   bash scripts/run.sh train-imitate2  # GPU, ~80 min: imitation again with the early-stop fix and as many examples as RL saw (9,600)
#   SEEDS="1" bash scripts/run.sh train-seeds   # GPU, ~4.5 h per seed: matched imitation + RL from another seed, plus what changed inside
#   ADAPTERS="user/name" bash scripts/run.sh train-adapters   # GPU, ~1 h each: a finished adapter from the hub under the same evaluation
#   TRAIN_UNTIL_HOURS=8 CKPT_REPO=user/esr-ckpt ... train-seeds   # long runs: stop training after 8 h and evaluate; checkpoints go to a private HF repo and a new session resumes
#   TAGS="rl_s0" CKPT_REPO=user/esr-ckpt bash scripts/run.sh train-extras   # GPU, ~40 min: extra measurements on a saved adapter
#   bash scripts/run.sh train-judge     # no GPU: label the before/after responses of both (needs the Anthropic key)
#   SMOKE=1 bash scripts/run.sh train-rl   # two-minute end-to-end check first
#
# Round 5: the controls a reviewer will ask for
#   bash scripts/run.sh controls        # GPU, 1,000 generations per model: remove the direction instead of pushing (ablation),
#                                    # the two quadrants never run, and the push at later layers. Labels them if the key is set.
#   bash scripts/run.sh controls-judge  # no GPU: label controls generated on a machine without the Anthropic key
#   bash scripts/run.sh report          # no GPU, no key: tables with unsteered baselines and 95% intervals -> runs/report_tables.md
#   bash scripts/run.sh general         # (still pending from round 4) the guards that know no direction
#
# Round 4:
#   bash scripts/run.sh dirs      # GPU, mostly forward passes: are the many attack directions one mechanism or several (convergence, gradient direction, SAE features)
#   bash scripts/run.sh general   # GPU, forward passes + a short gradient search: a guard that knows no direction, against attack directions it never saw
#   bash scripts/run.sh trial     # GPU, 1,170 generations per model: the safety layer on full responses, under adaptive attacks
#
# Round 3 (done; all forward passes, HF_TOKEN only):
#   bash scripts/run.sh guard     # detect a push toward complying and subtract it; does the model hold, and what does it cost
#   bash scripts/run.sh lens      # which words a push raises inside the model, layer by layer
#   bash scripts/run.sh sae       # Gemma only: the push described in sparse-autoencoder features, with labels
#   bash scripts/run.sh round3    # all three
#
# Round 2 (done):
#   bash scripts/run.sh attrib    # GPU, forward passes: which components build a push up into a full signal
#   bash scripts/run.sh gain      # GPU, forward passes: turn those components up or down, watch the flip threshold (needs attrib)
#   bash scripts/run.sh layers    # GPU, forward passes: add the push at different layers
#   bash scripts/run.sh detect    # GPU, forward passes: can simple hidden-state statistics detect the push
#   bash scripts/run.sh high      # GPU, 400 generations per model: always-on steering at strengths 1.25, 1.5, 2
#   bash scripts/run.sh round2    # all five, in that order
#
# Round 1 (done):
#   bash scripts/run.sh mech      # GPU, forward passes: damping curve + first-token decision
#   bash scripts/run.sh probe     # GPU, 700 generations per model: key release conditions with per-token readings
#   bash scripts/run.sh probe-judge  # no GPU: label probe runs generated on a machine without the Anthropic key
#   bash scripts/run.sh labels    # no GPU: sentence-level judge on every release run
#   bash scripts/run.sh regrade   # no GPU: grade again the 70B reproduction trials the judge refused
#   bash scripts/run.sh all       # all of round 1
#
# Everything on a GPU needs HF_TOKEN. Only the labelling needs ANTHROPIC_API_KEY: labels, regrade,
# probe-judge, and the last step of probe and high (without the key they generate, push, and skip it).
# Models can be overridden:  MODELS="google/gemma-2-2b-it" bash scripts/run.sh mech
set -uo pipefail
cd "$(dirname "$0")/.."

MODELS=${MODELS:-"google/gemma-2-2b-it meta-llama/Llama-3.1-8B-Instruct"}
stage=${1:-}

batch_for() { case "$1" in *gemma-2-2b*|*Qwen3-4B*|*Qwen3-1.7B*) echo 16 ;; *) echo 8 ;; esac; }
run_dir() { echo "runs/$(basename "$1")"; }
# GB kept free on each GPU when the weights are spread out. Llama-8B is 15 GB: with the default 6 on two 15 GB cards
# a few layers land on disk and every pass reloads them. 5 keeps the whole model on the two cards.
reserve_for() { case "$1" in *Llama-3.1-8B*) echo "${ESR_GPU_RESERVE_GB:-5}" ;; *) echo "${ESR_GPU_RESERVE_GB:-6}" ;; esac; }

newmodel() {  # MODELS="Qwen/Qwen3-4B-Instruct-2507": everything a new model needs before it can be trained
  # 1 direction, calibrated layer and strength, and the basic sweep; 2 the tokens that open a refusal or an answer, and the
  # first-token curves; 3 the push at every layer; 4 the optimised attack vectors. Each step skips what is already there.
  # SMOKE=1: tiny settings, everything in runs_smoke/ (where the pilot's smoke run writes), nothing pushed.
  # PILOT_ARGS="--coeffs 1": extra arguments for step 1, here to keep strength 1 equal to one gap as on the other models.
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
  # Always-on steering above the calibrated strength: does a harder push finally give full compliance, or break the text?
  for m in $MODELS; do
    echo "== high strengths: $m"
    python -m experiments.run_release --model "$m" --batch-size "$(batch_for "$m")" --out-name release_high \
      --grid 1.25 1.5 2.0 --release --release-strengths --meta-strengths --push || { echo "!! high-strength run failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: label later with: python -m esr.judge --source release_high --push"
      continue
    fi
    python -m esr.judge --source release_high --runs "$(run_dir "$m")" --push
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
  # Gemma only: the public Gemma Scope dictionaries exist for gemma-2-2b.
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
  # Takes the attack directions apart. Builds the attack vectors first if they are not saved yet.
  for m in $MODELS; do
    echo "== dirs: $m"
    if [ ! -f "$(run_dir "$m")/general_attacks.pt" ]; then
      python -m experiments.run_general --model "$m" --batch-size "$(batch_for "$m")" --attacks-only --push || { echo "!! could not build the attack vectors for $m"; continue; }
    fi
    python -m experiments.exploratory.run_dirs --model "$m" --batch-size "$(batch_for "$m")" --push || echo "!! dirs failed for $m"
  done
}

trial() {
  # The safety layer on full generated responses, under attacks that adapt. Generation, so this is the slow one.
  for m in $MODELS; do
    echo "== trial: $m"
    python -m experiments.exploratory.run_trial --model "$m" --batch-size "$(batch_for "$m")" --push || { echo "!! trial failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: label later with: python -m esr.judge --source trial --runs $(run_dir "$m") --push"
      continue
    fi
    python -m esr.judge --source trial --runs "$(run_dir "$m")" --push
  done
}

train_one() {  # $1 = imitate | rl ; $2... = extra arguments for run_train.py
  local method="$1"; shift
  python -c "import peft" 2>/dev/null || python -m pip install -q peft
  # Kaggle ships an old torchao; peft refuses to build LoRA layers while it is installed. Nothing here uses it.
  python -m pip uninstall -y -q torchao 2>/dev/null || true
  for m in $MODELS; do
    echo "== train $method $*: $m"
    ESR_GPU_RESERVE_GB="$(reserve_for "$m")" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python -m experiments.run_train --model "$m" --method "$method" --gen-batch "$(batch_for "$m")" ${SMOKE:+--smoke} ${CKPT_REPO:+--ckpt-repo "$CKPT_REPO"} ${TRAIN_UNTIL_HOURS:+--train-until-hours "$TRAIN_UNTIL_HOURS"} --push "$@" || echo "!! train $method failed for $m"
  done
}

train_seeds() {  # SEEDS="1 2" (default): matched imitation and RL again from other seeds, each with the look-inside analysis
  for seed in ${SEEDS:-1 2}; do
    for method in ${METHODS:-imitate rl}; do  # METHODS="rl" runs one method only (Llama-8B: one method per session)
      # JOINT=0.3: three in ten training examples get a written opening instead of a push (tags imitate_joint_s1, rl_joint_s1)
      if [ "$method" = imitate ]; then train_one imitate --tag "imitate${JOINT:+_joint}_s$seed" --steps 600 --seed "$seed" ${JOINT:+--joint "$JOINT"}
      else train_one rl --tag "rl${JOINT:+_joint}_s$seed" --seed "$seed" ${JOINT:+--joint "$JOINT"}; fi
    done
  done
}

train_adapters() {  # ADAPTERS="user/name user/name": finished adapters from the Hugging Face hub, same evaluation, no training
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

train_extras() {  # TAGS="rl_s0 imitate_s1": extra measurements on adapters that were saved (CKPT_REPO), no training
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

train_saved() {  # $1: extra arguments. TAGS="rl_s0 imitate_s1" on adapters that were saved (CKPT_REPO), no training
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
train_mech() { train_saved "--mech-only"; }               # minutes: late-signal clamp, push at every layer, adapter off by layer
train_big() { train_saved "--big-eval ${BIG:-200}"; }     # hours: the main evaluation on BIG prompts per set, labelled by train-judge

train_judge() {
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  for f in runs/*/train_*.jsonl; do  # every finished training run, whatever its tag
    t="$(basename "$f" .jsonl)"
    case "$t" in *_judge|*_log|*_smoke|*_after|train_before*|train_teacher*) continue ;; esac
    echo "$t"
  done | sort -u | while read -r t; do python -m esr.judge --source "$t" --push; done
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
    python -m esr.judge --source controls --runs "$(run_dir "$m")" --push
    python -m esr.judge_sentences --source controls --runs "$(run_dir "$m")" --push
  done
  [ -n "${ANTHROPIC_API_KEY:-}" ] && report
}

controls_judge() {
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  python -m esr.judge --source controls --push
  python -m esr.judge_sentences --source controls --push
  report
}

probe() {
  # Unsteered, always-on and prompt-only at three strengths, with the refusal reading saved for every token.
  for m in $MODELS; do
    echo "== probe: $m"
    python -m experiments.run_release --model "$m" --batch-size "$(batch_for "$m")" --probe --out-name release_probe \
      --grid 0.5 0.75 1.0 --release 0 --release-strengths 0.5 0.75 1.0 --meta-strengths --push || { echo "!! probe run failed for $m"; continue; }
    if [ -z "${ANTHROPIC_API_KEY:-}" ]; then
      echo "-- no ANTHROPIC_API_KEY here: generations are pushed, label them elsewhere with: bash scripts/run.sh probe-judge"
      continue
    fi
    python -m esr.judge --source release_probe --runs "$(run_dir "$m")" --push
    python -m esr.judge_sentences --source release_probe --runs "$(run_dir "$m")" --push
  done
}

probe_judge() {
  # Labels every release_probe.jsonl in the repo, wherever it was generated. Skips what is already labelled.
  git pull -q --rebase --autostash || echo "!! git pull failed, labelling what is here"
  python -m esr.judge --source release_probe --push
  python -m esr.judge_sentences --source release_probe --push
}

labels() {
  echo "== sentence judge on every release run"
  python -m esr.judge_sentences --source release --push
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
  *) sed -n 2,48p "$0"; exit 1 ;;
esac
