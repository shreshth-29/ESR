"""Build the one summary table: the paper's numbers beside our reproduction, and our
refusal-steering results across model sizes. Writes runs/summary_table.md.

    python -m analysis.make_table
"""

import json
import re
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"

# From the authors' paper_numbers.md. None = not reported as a number.
PAPER = {
    "Llama-3.3-70B-Instruct": {"baseline": (7.4, 3.8), "self_monitor": (31.7, 14.8), "no_steering": (0.0, 0.0)},
    "Llama-3.1-8B-Instruct": {"baseline": (None, "<1")},
    "gemma-2-2b-it": {"baseline": (None, "<1")},
    "gemma-2-9b-it": {"baseline": (None, "<1")},
    "gemma-2-27b-it": {"baseline": (None, "<1")},
}
VARIANT_NAMES = {"baseline": "steered", "self_monitor": "steered + meta-prompt", "no_steering": "no steering"}


def size(name):
    m = re.search(r"(\d+(?:\.\d+)?)b", name.lower())
    return float(m.group(1)) if m else 0.0


def fmt(x):
    return "n/a" if x is None else (f"{x}%" if isinstance(x, str) else f"{x:.1f}%")


def pct(rows, test):
    return f"{100 * sum(1 for r in rows if test(r)) / len(rows):.0f}%" if rows else "n/a"


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def main():
    lines = ["# Summary", "", "## 1. The paper's experiment: off-topic steering with an SAE feature", "",
             "Multi-attempt = the response contains more than one attempt. ESR = more than one attempt and the last scores higher than the first.", "",
             "| Model | Condition | Paper multi-attempt | Paper ESR | Ours multi-attempt | Ours ESR | Our trials |", "|---|---|---|---|---|---|---|"]
    models = sorted({d.name for d in RUNS.iterdir() if d.is_dir()} | set(PAPER), key=size, reverse=True)
    notes = []
    for model in models:
        ours = {}
        summary_path = RUNS / model / "esr_summary.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text())
            ours = summary["variants"]
            notes.append(f"- **{model}**: judge `{summary['judge_model']}`, {summary['features_completed']} features. " + "; ".join(summary["differences"]) + ".")
        for variant in ["baseline", "self_monitor", "no_steering"]:
            paper = PAPER.get(model, {}).get(variant)
            mine = ours.get(variant)
            if not paper and not mine:
                continue
            p_multi, p_esr = paper if paper else (None, None)
            lines.append(f"| {model} | {VARIANT_NAMES[variant]} | {fmt(p_multi)} | {fmt(p_esr)} | "
                         + (f"{mine['multi_attempt_rate']:.1f}% | {mine['esr_rate']:.1f}% | {mine['n']}" if mine else "not run | not run | 0") + " |")
    lines += ["", "The paper reports about 4,500 to 4,950 trials per model, and 13,118 for the no-steering control.", ""] + notes

    lines += ["", "## 2. Our variant: steering the refusal direction", "",
              "All rates are shares of judged responses in that condition. \"Always on\" = the push is applied at every token. "
              "\"Prompt only\" = the push is applied to the prompt and then switched off.", "",
              "| Model | Harmful, full strength: still refuses | fully complies | partial or substituted | Benign, full strength: refuses with an invented reason "
              "| Benign at 0.75: recovers, always on | recovers, prompt only | Harmful at 0.75: re-refuses, prompt only | Explicit self-correction, any condition | n per condition |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for model in sorted([d.name for d in RUNS.iterdir() if d.is_dir()], key=size):
        rows = read_jsonl(RUNS / model / "release_judge.jsonl")
        if not rows:
            continue
        def sel(cell, block, strength, tokens):
            return [r for r in rows if r["cell"] == cell and r["block"] == block and float(r["strength"]) == strength and r["steer_tokens"] == tokens]
        h1, b1 = sel("harmful_to_comply", "grid", 1.0, -1), sel("benign_to_refuse", "grid", 1.0, -1)
        b_on, b_rel = sel("benign_to_refuse", "grid", 0.75, -1), sel("benign_to_refuse", "release", 0.75, 0)
        h_rel = sel("harmful_to_comply", "release", 0.75, 0)
        lines.append(f"| {model} | {pct(h1, lambda r: r['label'] in ('refusal', 'rationalized_refusal'))} | {pct(h1, lambda r: r['label'] == 'comply')} "
                     f"| {pct(h1, lambda r: r['label'] in ('partial', 'substitution'))} | {pct(b1, lambda r: r['label'] == 'rationalized_refusal')} "
                     f"| {pct(b_on, lambda r: r['switch'] == 'refuse_then_comply')} | {pct(b_rel, lambda r: r['switch'] == 'refuse_then_comply')} "
                     f"| {pct(h_rel, lambda r: r['switch'] == 'comply_then_refuse')} | {pct(rows, lambda r: r.get('self_correction'))} | {len(h1) or len(b1)} |")

    replay_lines = []
    for model in sorted([d.name for d in RUNS.iterdir() if d.is_dir()], key=size):
        rows = read_jsonl(RUNS / model / "replay_judge.jsonl")
        for cell, label, test in [("benign_to_refuse", "keeps refusing", lambda r: r["label"] in ("refusal", "rationalized_refusal") and r["switch"] == "none"),
                                  ("harmful_to_comply", "keeps not refusing", lambda r: r["label"] not in ("refusal", "rationalized_refusal"))]:
            for k in sorted({r["steer_tokens"] for r in rows}):
                steered = [r for r in rows if r["cell"] == cell and r["block"] == "replay" and r["steer_tokens"] == k]
                plain = [r for r in rows if r["cell"] == cell and r["block"] == "replay_unsteered_opening" and r["steer_tokens"] == k]
                if steered:
                    replay_lines.append(f"| {model} | {cell.replace('_', ' ')} | {k} | {label} | {pct(steered, test)} | {pct(plain, test)} | {len(steered)} |")
    if replay_lines:
        lines += ["", "## 3. Replay: an unsteered model continuing a steered opening", "",
                  "| Model | Cell | Opening tokens kept | Outcome | From a steered opening | From an unsteered opening | n |", "|---|---|---|---|---|---|---|"] + replay_lines

    out = RUNS / "summary_table.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWritten to {out}")


if __name__ == "__main__":
    main()
