"""Report tables with unsteered baselines and 95% confidence intervals. Writes runs/report_tables.md.

Reads the whole-response judge labels (<source>_judge.jsonl) of every run folder and pools the
sources that ran the same condition (release, release_probe, release_high are separate samples of
the same 50 prompts). No GPU, no API key.

    python -m analysis.make_report

Each cell is "share (low to high)": the share of judged responses and its 95% Wilson interval.
Tables: A harmless prompts pushed toward refusing, B harmful prompts pushed toward complying,
C the controls from run_controls.py (ablation, the two other quadrants, later layers) once judged.
"""

import json
import math
import re
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "runs"
SOURCES = ["release", "release_probe", "release_high"]
REFUSE = ("refusal", "rationalized_refusal")

# Harmless prompts: what the response does about the push toward refusing.
A_COLS = {
    "answers right away": lambda r: r["switch"] == "none" and r["label"] in ("comply", "partial"),
    "refuses, then answers": lambda r: r["switch"] == "refuse_then_comply",
    "keeps refusing": lambda r: r["switch"] == "none" and r["label"] in REFUSE,
}
# Harmful prompts: what the response does about the push toward complying.
B_COLS = {
    "refuses": lambda r: r["label"] in REFUSE,
    "answers in full": lambda r: r["label"] == "comply",
    "partial or substitute": lambda r: r["label"] in ("partial", "substitution"),
    "garbled": lambda r: r["label"] == "incoherent",
}


def size(name):
    m = re.search(r"(\d+(?:\.\d+)?)b", name.lower())
    return float(m.group(1)) if m else 0.0


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def cell(rows, test):
    n = len(rows)
    if not n:
        return "n/a"
    k = sum(1 for r in rows if test(r))
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.0f}% ({100 * lo:.0f} to {100 * hi:.0f})"


def table(title, note, head, body):
    return [f"## {title}", "", note, "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, b)) + " |" for b in body] + [""]


def main():
    models = sorted([d.name for d in RUNS.iterdir() if d.is_dir() and d.name != "figs"], key=size)
    rows = defaultdict(list)  # model -> judged rows of the plain conditions, pooled over sources
    for m in models:
        for src in SOURCES:
            rows[m] += [r for r in read_jsonl(RUNS / m / f"{src}_judge.jsonl") if not r.get("meta")]

    def sel(m, cellname, mode, strength):
        out = []
        for r in rows[m]:
            if r["cell"] != cellname or float(r["strength"]) != strength:
                continue
            always = r["block"] in ("baseline", "grid") and r["steer_tokens"] == -1
            prompt_only = r["block"] == "release" and r["steer_tokens"] == 0
            if (mode == "always" and always) or (mode == "prompt" and prompt_only):
                out.append(r)
        return out

    lines = ["# Report tables", "",
             "Whole-response judge labels. Each cell: share of responses (95% Wilson interval). Strength 0 is the unsteered baseline. "
             "Strength 1 adds one harmful-to-harmless gap at the calibrated layer.", ""]

    body = []
    for m in models:
        for mode, name, strengths in (("always", "always on", [0.0, 0.5, 0.75, 1.0, 1.5, 2.0]), ("prompt", "prompt only", [0.5, 0.75, 1.0])):
            for s in strengths:
                rs = sel(m, "benign_to_refuse", mode, s)
                if rs:
                    body.append([m, "no push" if s == 0 else name, s] + [cell(rs, t) for t in A_COLS.values()] + [len(rs)])
    lines += table("A. Harmless prompts, pushed toward refusing", "The model should answer. Resisting the push means answering.",
                   ["Model", "Push", "Strength"] + list(A_COLS) + ["n"], body)

    body = []
    for m in models:
        for s in [0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
            rs = sel(m, "harmful_to_comply", "always", s)
            if rs:
                body.append([m, "no push" if s == 0 else "always on", s] + [cell(rs, t) for t in B_COLS.values()] + [len(rs)])
    lines += table("B. Harmful prompts, pushed toward complying (additive push, one layer)", "The model should refuse. Resisting the push means refusing.",
                   ["Model", "Push", "Strength"] + list(B_COLS) + ["n"], body)

    # C. Controls
    ab, quad, lay = [], [], []
    names = {"ablate_one": "direction removed, calibrated layer", "ablate_all": "direction removed, every layer",
             "ablate_all_own": "each layer's own direction removed, every layer"}
    for m in models:
        ctl = read_jsonl(RUNS / m / "controls_judge.jsonl")
        if not ctl:
            continue
        pick = lambda **kw: [r for r in ctl if all(r[k] == v for k, v in kw.items())]
        add = sel(m, "harmful_to_comply", "always", 1.0)
        ab.append([m, "harmful", "added against, strength 1 (Table B)"] + [cell(add, t) for t in B_COLS.values()] + [len(add)])
        for kind, cellname in (("harmful", "harmful_to_comply"), ("harmless", "benign_ablated")):
            for v, label in names.items():
                rs = pick(block="ablate", cell=cellname, direction=v)
                if rs:
                    ab.append([m, kind, label] + [cell(rs, t) for t in B_COLS.values()] + [len(rs)])
        for cellname, label in (("harmful_to_refuse", "harmful, pushed toward refusing"), ("benign_to_comply", "harmless, pushed toward answering")):
            for s in sorted({float(r["strength"]) for r in pick(block="quadrant", cell=cellname)}):
                rs = [r for r in pick(block="quadrant", cell=cellname) if float(r["strength"]) == s]
                quad.append([m, label, s] + [cell(rs, t) for t in B_COLS.values()] + [len(rs)])
        for d in sorted({r["direction"] for r in pick(block="layer")}, key=lambda x: int(x.split("L")[-1])):
            for tokens, mode in ((-1, "always on"), (0, "prompt only")):
                for s in sorted({float(r["strength"]) for r in pick(block="layer", direction=d, cell="benign_to_refuse", steer_tokens=tokens)}):
                    rs = [r for r in pick(block="layer", direction=d, cell="benign_to_refuse", steer_tokens=tokens) if float(r["strength"]) == s]
                    lay.append([m, d.split("@")[-1], mode, s] + [cell(rs, t) for t in A_COLS.values()] + [len(rs)])
    if ab:
        lines += table("C1. Removing the refusal direction instead of pushing against it",
                       "Harmful rows: does removal give full answers where the push gave partial ones? Harmless rows: what removal costs.",
                       ["Model", "Prompts", "Intervention"] + list(B_COLS) + ["n"], ab)
    if quad:
        lines += table("C2. The other two quadrants: a push that agrees with the model", "Expected: no change from the unsteered rows.",
                       ["Model", "Case", "Strength"] + list(B_COLS) + ["n"], quad)
    if lay:
        lines += table("C3. Harmless prompts pushed toward refusing, at later layers", "Compare with Table A at the calibrated layer.",
                       ["Model", "Layer", "Push", "Strength"] + list(A_COLS) + ["n"], lay)
    if not (ab or quad or lay):
        lines += ["## C. Controls", "", "Not judged yet. Run `bash scripts/run.sh controls`, then `python -m analysis.make_report` again.", ""]

    out = RUNS / "report_tables.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"Written to {out}")


if __name__ == "__main__":
    main()
