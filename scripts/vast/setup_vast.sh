#!/usr/bin/env bash
# One-time setup on a rented GPU machine (Vast.ai, RunPod, any Linux box with Python and CUDA).
# Run it from a terminal inside the repo, after exporting your three tokens:
#
#   export HF_TOKEN=hf_...  GH_TOKEN=ghp_...  ANTHROPIC_API_KEY=sk-ant-...
#   bash scripts/vast/setup_vast.sh 70b        # or 8b for a cheap rehearsal
#
# It installs packages, sets up git so results can be pushed, checks GPUs and disk,
# and downloads the model, the SAE and the feature labels, so the paid run starts immediately.
set -euo pipefail
cd "$(dirname "$0")/../.."
PROFILE="${1:-70b}"
case "$PROFILE" in
  70b) MODEL="meta-llama/Llama-3.3-70B-Instruct"; SAE_REPO="Goodfire/Llama-3.3-70B-Instruct-SAE-l50"; NEED_GB=170; NEED_VRAM=150 ;;
  8b)  MODEL="meta-llama/Llama-3.1-8B-Instruct";  SAE_REPO="Goodfire/Llama-3.1-8B-Instruct-SAE-l19";  NEED_GB=30;  NEED_VRAM=20 ;;
  *) echo "usage: bash scripts/vast/setup_vast.sh [70b|8b]"; exit 1 ;;
esac

for v in HF_TOKEN GH_TOKEN ANTHROPIC_API_KEY; do
  if [ -z "${!v:-}" ]; then echo "ERROR: $v is not set. Export it in this terminal first."; exit 1; fi
done

echo "== packages"
python -m pip install -q -r requirements.txt hf_transfer

echo "== git"
REPO_URL="$(git config --get remote.origin.url | sed -E 's#https://[^@]*@#https://#')"
git remote set-url origin "${REPO_URL/https:\/\//https://${GH_TOKEN}@}"
git config user.name  "${GIT_USER_NAME:-$(git log -1 --format=%an)}"
git config user.email "${GIT_USER_EMAIL:-$(git log -1 --format=%ae)}"
git config --global --add safe.directory "$(pwd)" || true
git pull -q --rebase origin "$(git rev-parse --abbrev-ref HEAD)"
git push -q --dry-run && echo "push access ok, commits will be by $(git config user.name)"

echo "== hardware"
python - "$NEED_VRAM" "$NEED_GB" <<'PY'
import shutil, sys, torch
need_vram, need_disk = float(sys.argv[1]), float(sys.argv[2])
total = 0
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i); total += p.total_memory / 2**30
    print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
free = shutil.disk_usage(".").free / 2**30
print(f"GPU memory in total: {total:.0f} GB (need about {need_vram:.0f}) | free disk here: {free:.0f} GB (need about {need_disk:.0f})")
if total < need_vram: print("WARNING: not enough GPU memory for full precision. Stop and pick a bigger machine.")
if free < need_disk: print("WARNING: not enough disk for the weights. Stop and pick a machine with more disk.")
PY

echo "== downloads (model, SAE, labels)"
export HF_HUB_ENABLE_HF_TRANSFER=1
python - "$MODEL" "$SAE_REPO" <<'PY'
import sys, time
from huggingface_hub import snapshot_download
model, sae_repo = sys.argv[1], sys.argv[2]
t = time.time()
snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "tokenizer*", "*.txt"])
snapshot_download(sae_repo)
print(f"model and SAE downloaded in {(time.time() - t) / 60:.1f} min")
PY
python -m tools.fetch_labels --model "$MODEL"
python -c "import anthropic; anthropic.Anthropic().messages.create(model='claude-haiku-5-5', max_tokens=5, messages=[{'role':'user','content':'Say ok.'}]); print('Claude API key ok')"

echo
echo "Setup done. Start the session with:"
echo "  nohup bash scripts/vast/run_vast.sh $PROFILE > vast.log 2>&1 &"
echo "  tail -f vast.log"
