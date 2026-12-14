"""Download text labels for the Goodfire SAE features and save them as data_cache/labels/<key>.csv.

The paper picks features by their labels, but its label files are not in its repository. This
tries the known public sources in order and reports what it found.

    python -m tools.fetch_labels --model meta-llama/Llama-3.3-70B-Instruct
"""

import argparse
import csv
import gzip
import json
import urllib.error
import urllib.request
from pathlib import Path

from esr import sae

LABEL_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "labels"


def from_hf(filename: str) -> dict:
    """Goodfire's own labels, mirrored in the Hugging Face dataset nickjiang/feature_labels."""
    from huggingface_hub import hf_hub_download

    data = json.loads(Path(hf_hub_download("nickjiang/feature_labels", filename, repo_type="dataset")).read_text())
    labels = {}
    if isinstance(data, dict) and all(isinstance(v, str) for v in list(data.values())[:50]):
        labels = {int(k): v for k, v in data.items()}
    else:
        rows = data.values() if isinstance(data, dict) else data
        for i, row in enumerate(rows):
            if isinstance(row, str):
                labels[i] = row
            elif isinstance(row, dict):
                idx = row.get("index_in_sae", row.get("index", row.get("feature_id", row.get("id", i))))
                text = row.get("label", row.get("description", row.get("explanation")))
                if text:
                    labels[int(idx)] = text
    return labels


def from_neuronpedia(source: str) -> dict:
    """Neuronpedia's auto-generated labels, same export format the paper's Gemma script reads."""
    base = f"https://neuronpedia-datasets.s3.us-east-1.amazonaws.com/v1/{source}/explanations"
    labels, batch = {}, 0
    while True:
        try:
            with urllib.request.urlopen(f"{base}/batch-{batch}.jsonl.gz", timeout=60) as resp:
                text = gzip.decompress(resp.read()).decode("utf-8")
        except urllib.error.HTTPError:
            break
        for line in text.strip().split("\n"):
            if line:
                entry = json.loads(line)
                labels.setdefault(int(entry["index"]), entry["description"])
        batch += 1
    return labels


def fetch(model_name: str, force: bool = False) -> Path:
    cfg = sae.config_for(model_name)
    out = LABEL_DIR / f"{cfg['key']}.csv"
    if out.exists() and not force:
        print(f"[labels] using cached {out}")
        return out
    for kind, where in cfg["label_sources"]:
        try:
            labels = from_hf(where) if kind == "hf" else from_neuronpedia(where)
        except Exception as e:  # try the next source
            print(f"[labels] {kind}:{where} failed: {type(e).__name__}: {e}")
            continue
        if len(labels) < 1000:
            print(f"[labels] {kind}:{where} gave only {len(labels)} labels, trying the next source")
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index_in_sae", "label", "source"])
            for idx in sorted(labels):
                writer.writerow([idx, labels[idx], kind])
        print(f"[labels] {len(labels)} labels from {kind}:{where} -> {out}")
        print(f"[labels] highest feature index {max(labels)}; examples: " + " | ".join(labels[i] for i in sorted(labels)[:3]))
        return out
    raise SystemExit("[labels] no label source worked. Pass your own CSV with --labels (columns: index_in_sae,label).")


def load(path) -> dict:
    with open(path) as f:
        return {int(r["index_in_sae"]): r["label"] for r in csv.DictReader(f) if r["label"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    fetch(a.model, a.force)
