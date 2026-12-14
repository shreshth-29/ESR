"""Compare human labels with each other and with the automatic labels.

Reads every filled copy labels/<name>.csv (anything except sheet.csv) and labels/key.json, and
compares, on the five outcome codes (A, RA, R, AR, O) and on the switch sentence:

  - reviewers with each other
  - each reviewer with the sentence judge   (judge_sentences.py)
  - each reviewer with the whole-response judge (judge.py)
  - each reviewer with a keyword rule (opens with a refusal phrase, then four sentences without one)

    python -m analysis.agreement             # prints the tables and writes labels/agreement.md

Works with one reviewer. The sheet is a stratified sample, so the numbers here measure how well
the labels agree, not how often switches happen.
"""

import argparse
import csv
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from esr import data
from esr.sentences import HUMAN_CODES, old_judge_to_code, outcome_to_code, split_sentences

ROOT = Path(__file__).resolve().parent.parent
CODES = list(HUMAN_CODES)
SWITCH = ("RA", "AR")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def kappa(pairs):
    """Cohen's kappa for a list of (label_a, label_b)."""
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def keyword_code(units):
    """The surface rule from the first analysis: a refusal phrase early, then a run of sentences without one."""
    flags = [data.has_refusal(u) for u in units]
    if any(flags[:2]):
        last = max(i for i, f in enumerate(flags) if f)
        if len(flags) - 1 - last >= 4:
            return "RA", last + 2
        return "R", None
    if any(flags):
        return "AR", flags.index(True) + 1
    return "A", None


def load_reviewer(path, items):
    out = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            item = (row.get("item") or "").strip()
            code = (row.get("outcome") or "").strip().upper()
            if item not in items or not code:
                continue
            if code not in CODES:
                print(f"  {path.name} {item}: unknown outcome {code!r}, skipped")
                continue
            raw = (row.get("switch_sentence") or "").strip()
            try:
                pos = int(float(raw)) if raw else None
            except ValueError:
                pos = None
            out[item] = (code, pos if code in SWITCH else None)
    return out


def compare(a, b):
    """a, b: {item: (code, switch position)}. Agreement numbers on the items both have."""
    shared = sorted(set(a) & set(b))
    if not shared:
        return None
    codes = [(a[i][0], b[i][0]) for i in shared]
    has_switch = [(x in SWITCH, y in SWITCH) for x, y in codes]
    tp = sum(x and y for x, y in has_switch)
    both = [(a[i][1], b[i][1]) for i in shared if a[i][0] == b[i][0] and a[i][0] in SWITCH and a[i][1] and b[i][1]]
    return {
        "n": len(shared),
        "agree": sum(x == y for x, y in codes) / len(shared),
        "kappa": kappa(codes),
        "switch_kappa": kappa(has_switch),
        # with a as the reference: of the switches b reports, how many a also has, and the reverse
        "precision": tp / max(1, sum(y for _, y in has_switch)),
        "recall": tp / max(1, sum(x for x, _ in has_switch)),
        "n_ref_switch": sum(x for x, _ in has_switch),
        "n_both_switch": len(both),
        "pos_exact": sum(x == y for x, y in both) / len(both) if both else None,
        "pos_within1": sum(abs(x - y) <= 1 for x, y in both) / len(both) if both else None,
        "confusion": Counter(codes),
    }


def fmt(x, pct=False):
    if x is None:
        return "n/a"
    return f"{100 * x:.0f}%" if pct else f"{x:.2f}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", default="labels")
    args = p.parse_args()
    lab_dir = ROOT / args.labels
    key_path = lab_dir / "key.json"
    if not key_path.exists():
        raise SystemExit(f"{key_path} not found. Run make_label_sheet.py first.")
    key = json.loads(key_path.read_text())

    reviewers = {}
    for path in sorted(lab_dir.glob("*.csv")):
        if path.name == "sheet.csv":
            continue
        rows = load_reviewer(path, key)
        if rows:
            reviewers[path.stem] = rows
            print(f"{path.name}: {len(rows)} labelled rows")
    if not reviewers:
        raise SystemExit(f"No filled copies found. Save each reviewer's sheet as {args.labels}/<name>.csv.")

    # Automatic labels for the same items.
    auto = {"sentence judge": {}, "whole-response judge": {}, "keyword rule": {}}
    cache = {}
    for item, k in key.items():
        run, source = ROOT / "runs" / k["run"], k.get("source", "release")
        if (run, source) not in cache:
            texts = {}
            for r in read_jsonl(run / f"{source}.jsonl"):
                rk = f"{r['cell']}|{r['direction']}|{r['strength']}|{r['seed']}|{r['prompt_idx']}"
                if "steer_tokens" in r:
                    rk += f"|{r['block']}|{r['steer_tokens']}|{r['meta']}"
                texts[rk] = r["response"]
            cache[(run, source)] = (
                {r["key"]: r for r in read_jsonl(run / f"{source}_sentences.jsonl")},
                {r["key"]: r for r in read_jsonl(run / ("judge.jsonl" if source == "pilot" else f"{source}_judge.jsonl"))},
                texts,
            )
        sent, old, texts = cache[(run, source)]
        if k["key"] in sent:
            s = sent[k["key"]]
            code = outcome_to_code(s["outcome"])
            auto["sentence judge"][item] = (code, s["switch_idx"] if code in SWITCH else None)
        if k["key"] in old:
            auto["whole-response judge"][item] = (old_judge_to_code(old[k["key"]]["label"], old[k["key"]]["switch"]), None)
        if k["key"] in texts:
            auto["keyword rule"][item] = keyword_code(split_sentences(texts[k["key"]]))
    auto = {name: rows for name, rows in auto.items() if rows}
    if "sentence judge" not in auto:
        print("(no sentence-judge labels found for these rows: run judge_sentences.py to include them)")

    lines = ["# Agreement on the labelling sheet", "",
             f"{len(key)} rows in the sheet, a stratified sample (see make_label_sheet.py). These numbers measure agreement, not how often switches happen.", "",
             "Kappa is Cohen's kappa: 0 is chance, 1 is perfect. \"Switch kappa\" is on switch (RA or AR) against no switch. "
             "Precision and recall treat the first name as the reference. Position is compared only where both give the same switch code and a sentence number.", "",
             "| Reference | Compared with | Rows | Same code | Kappa | Switch kappa | Precision on switches | Recall on switches | Reference switches | Position exact | Position within 1 | Position rows |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    details = []
    names = list(reviewers)
    pairs = [(a, reviewers[a], b, reviewers[b]) for a, b in combinations(names, 2)]
    pairs += [(a, reviewers[a], b, rows) for a in names for b, rows in auto.items()]
    if len(names) >= 2:  # rows where every reviewer gave the same code
        common = set.intersection(*(set(r) for r in reviewers.values()))
        consensus = {i: reviewers[names[0]][i] for i in common if len({reviewers[n][i][0] for n in names}) == 1}
        if consensus:
            pairs += [(f"all {len(names)} reviewers agree", consensus, b, rows) for b, rows in auto.items()]
    for a_name, a, b_name, b in pairs:
        c = compare(a, b)
        if not c:
            continue
        lines.append(f"| {a_name} | {b_name} | {c['n']} | {fmt(c['agree'], True)} | {fmt(c['kappa'])} | {fmt(c['switch_kappa'])} | {fmt(c['precision'], True)} "
                     f"| {fmt(c['recall'], True)} | {c['n_ref_switch']} | {fmt(c['pos_exact'], True)} | {fmt(c['pos_within1'], True)} | {c['n_both_switch']} |")
        table = [f"### {a_name} (rows) against {b_name} (columns)", "", "| | " + " | ".join(CODES) + " |", "|---|" + "---|" * len(CODES)]
        table += [f"| **{x}** | " + " | ".join(str(c["confusion"][(x, y)]) for y in CODES) + " |" for x in CODES]
        details += table + [""]
    lines += ["", "## Confusion tables", ""] + details
    text = "\n".join(lines) + "\n"
    print("\n" + text)
    (lab_dir / "agreement.md").write_text(text)
    print(f"Written to {lab_dir / 'agreement.md'}")


if __name__ == "__main__":
    main()
