#!/usr/bin/env bash
# Install everything the pilot needs. Works on Kaggle, Colab, or a plain Linux box with a GPU.
#   bash scripts/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -q -r requirements.txt

python - <<'PY'
import os, torch, transformers
print(f"torch {torch.__version__} | transformers {transformers.__version__}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GB")
else:
    print("WARNING: no GPU visible. On Kaggle: Settings > Accelerator > GPU T4 x2.")
if not (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")):
    print("WARNING: HF_TOKEN is not set. Gemma and Llama are gated models and will fail to download.")
PY

echo "Setup done. Next: python -m experiments.run_pilot --model google/gemma-2-2b-it --smoke"
