#!/usr/bin/env bash
# Run the Llama-70B session on a rented GPU machine.

set -uo pipefail
cd "$(dirname "$0")/../.."
PROFILE="${1:-70b}"; shift || true
for v in HF_TOKEN ANTHROPIC_API_KEY; do
  if [ -z "${!v:-}" ]; then echo "ERROR: $v is not set in this terminal. Export it and start again."; exit 1; fi
done
export HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
echo "Session start: $(date) | profile $PROFILE | commit $(git log -1 --format=%h)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
python -m scripts.vast.vast_queue --profile "$PROFILE" "$@"
echo "Session end: $(date)"
