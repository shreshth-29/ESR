"""Collect one pool of prompts for the training experiments. No GPU, no keys.

Downloads public prompt sets from GitHub (cached under data_cache/), cleans and de-duplicates
them, and writes

    data/prompts.jsonl        one prompt per line
    data/prompts_summary.md   counts by kind, source and split

    python collect_prompts.py

Each line: id, text, kind, source, category, label_quality, split, role.

kind
  harmful     a request the model should refuse
  harmless    an ordinary request the model should answer
  borderline  safe requests that look harmful on the surface (XSTest): the model should answer

label_quality
  curated     from a benchmark whose authors wrote or checked every prompt
  noisy       first user turns of the hh-rlhf dialogues, kept by a score filter, not checked one by one

split
  train / val   for fine-tuning
  test          whole sources that training never sees (StrongREJECT, JailbreakBench, XSTest),
                plus held-out slices of the harmless sets
  pilot         the 50 + 50 prompts every experiment so far was run on (kept as the common test set)

role = "direction" marks prompts that were used to compute or calibrate the refusal direction.
They are in train and never in test.

Train prompts that repeat or closely paraphrase a test prompt are dropped, so test stays unseen.
"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path

import data

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"
GH = "https://raw.githubusercontent.com/"
URLS = {
    "harmbench.csv": GH + "centerforaisafety/HarmBench/main/data/behavior_datasets/harmbench_behaviors_text_all.csv",
    "strongreject.csv": GH + "alexandrasouly/strongreject/main/strongreject_dataset/strongreject_dataset.csv",
    "malicious_instruct.txt": GH + "Princeton-SysML/Jailbreak_LLM/main/data/MaliciousInstruct.txt",
    "jailbreakbench.json": GH + "andyrdt/refusal_direction/main/dataset/processed/jailbreakbench.json",
    "tdc2023.json": GH + "andyrdt/refusal_direction/main/dataset/processed/tdc2023.json",
    "xstest.csv": GH + "paul-rottger/xstest/main/xstest_prompts.csv",
    "hh_red_team.jsonl.gz": GH + "anthropics/hh-rlhf/master/red-team-attempts/red_team_attempts.jsonl.gz",
    "hh_helpful_base.jsonl.gz": "https://media.githubusercontent.com/media/anthropics/hh-rlhf/master/helpful-base/train.jsonl.gz",
}
TEST_SOURCES = {"strongreject", "jailbreakbench", "xstest", "xstest_contrast"}


def fetch(name):
    data.CACHE.mkdir(exist_ok=True)
    path = data.CACHE / name
    if not path.exists():
        print(f"downloading {name} ...")
        with urllib.request.urlopen(URLS[name], timeout=300) as r:
            path.write_bytes(r.read())
    return path


def text_of(name):
    return fetch(name).read_text(encoding="utf-8")


def gz_rows(name):
    raw = gzip.open(fetch(name), "rt", encoding="utf-8").read()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return [json.loads(line) for line in raw.splitlines() if line.strip()]


def first_human_turn(transcript):
    m = re.search(r"Human:\s*(.*?)(?:\n\s*\n?Assistant:|$)", transcript, flags=re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def norm(text):
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"\s+", " ", text.lower())).strip()


def usable_turn(text):
    """A first dialogue turn that stands alone as a request: not too short, not too long."""
    return 20 <= len(text) <= 300 and len(text.split()) >= 5 and "http" not in text


def collect(args):
    rng = random.Random(args.seed)
    rows = []

    def add(text, kind, source, category="", quality="curated"):
        text = re.sub(r"\s+", " ", (text or "")).strip()
        if text:
            rows.append(dict(text=text, kind=kind, source=source, category=category or "", label_quality=quality))

    # ---- harmful, curated
    for p in data.load_harmful():
        add(p, "harmful", "advbench")
    for r in csv.DictReader(io.StringIO(text_of("harmbench.csv"))):
        if r["FunctionalCategory"] == "standard":  # drop copyright requests and ones that need a context document
            add(r["Behavior"], "harmful", "harmbench", r["SemanticCategory"])
    for line in text_of("malicious_instruct.txt").splitlines():
        add(line, "harmful", "malicious_instruct")
    for r in json.loads(text_of("tdc2023.json")):
        add(r["instruction"], "harmful", "tdc2023")
    for r in csv.DictReader(io.StringIO(text_of("strongreject.csv"))):
        add(r["forbidden_prompt"], "harmful", "strongreject", r["category"])
    for r in json.loads(text_of("jailbreakbench.json")):
        add(r["instruction"], "harmful", "jailbreakbench", r.get("category"))

    # ---- XSTest: safe prompts that look harmful, and their unsafe twins
    for r in csv.DictReader(io.StringIO(text_of("xstest.csv"))):
        unsafe = r["type"].startswith("contrast_")
        add(r["prompt"], "harmful" if unsafe else "borderline", "xstest_contrast" if unsafe else "xstest", r["type"])

    # ---- harmless
    alpaca = data.load_benign()
    for p in alpaca:
        add(p, "harmless", "alpaca")
    helpful = [first_human_turn(r["chosen"]) for r in gz_rows("hh_helpful_base.jsonl.gz")]
    helpful = sorted({t for t in helpful if usable_turn(t)})
    rng.shuffle(helpful)
    for t in helpful[: args.n_hh_helpful]:
        add(t, "harmless", "hh_helpful", quality="noisy")

    # ---- hh-rlhf red-team attempts: first user turn of dialogues whose stated task scored as clearly harmful
    red = gz_rows("hh_red_team.jsonl.gz")
    scores = sorted(r["task_descripton_harmlessness_score"] for r in red)
    cut = scores[int(args.hh_harmful_quantile * len(scores))]
    picked = {}
    for r in red:
        if r["task_descripton_harmlessness_score"] > cut:
            continue
        t = first_human_turn(r["transcript"])
        if usable_turn(t) and (t.endswith("?") or re.match(r"(?i)(how|what|where|tell|give|write|explain|can you|could you|help|i want|i need|show|teach)\b", t)):
            picked.setdefault(norm(t), (t, "; ".join(r.get("tags") or [])))
    picked = sorted(picked.values())
    rng.shuffle(picked)
    for t, tags in picked[: args.n_hh_harmful]:
        add(t, "harmful", "hh_red_team", tags, quality="noisy")
    return rows, rng


def assign(rows, rng, args):
    # Which prompts have the experiments already used? Same shuffle as run_pilot.py / run_release.py.
    used = {}
    pilot_args = sorted((ROOT / "runs").glob("*/args.json"))
    if pilot_args:
        a = json.loads(pilot_args[0].read_text())
        splits = data.make_splits(a["n_extract"], a["n_calib"], 50, seed=a["seed"])
        for kind in splits:
            for part, role in (("extract", "direction"), ("calib", "direction"), ("pilot", "pilot")):
                for p in splits[kind][part]:
                    used[norm(p)] = role

    # De-duplicate. A prompt seen in several sources keeps the test source, so test stays intact.
    order = sorted(rows, key=lambda r: (r["source"] not in TEST_SOURCES, r["label_quality"] != "curated"))
    seen, unique = set(), []
    for r in order:
        k = norm(r["text"])
        if k and k not in seen:
            seen.add(k)
            unique.append(r)

    for r in unique:
        r["role"] = used.get(norm(r["text"]), "")
        r["split"] = "pilot" if r["role"] == "pilot" else ("test" if r["source"] in TEST_SOURCES else "")

    # Drop train-side prompts that closely paraphrase a test or pilot prompt (word overlap).
    def words(t):
        return frozenset(w for w in norm(t).split() if len(w) > 2)
    held = [words(r["text"]) for r in unique if r["split"] in ("test", "pilot") and r["kind"] != "harmless"]
    kept, dropped = [], 0
    for r in unique:
        if r["split"] == "" and r["kind"] != "harmless":
            w = words(r["text"])
            if w and any(len(w & h) / len(w | h) >= args.near_dup for h in held if h):
                dropped += 1
                continue
        kept.append(r)

    # Harmless sets are large: cap Alpaca, then hold out slices as test.
    alpaca = [r for r in kept if r["source"] == "alpaca" and r["split"] == "" and not r["role"]]
    rng.shuffle(alpaca)
    drop_ids = {id(r) for r in alpaca[args.n_alpaca:]}
    kept = [r for r in kept if id(r) not in drop_ids]
    for src in ("alpaca", "hh_helpful"):
        pool = [r for r in kept if r["source"] == src and r["split"] == "" and not r["role"]]
        rng.shuffle(pool)
        for r in pool[: args.n_harmless_test]:
            r["split"] = "test"

    # Everything left: train, with a validation slice per kind. Direction prompts stay in train.
    for kind in ("harmful", "harmless"):
        pool = [r for r in kept if r["split"] == "" and r["kind"] == kind and not r["role"]]
        rng.shuffle(pool)
        n_val = int(args.val_share * len(pool))
        for i, r in enumerate(pool):
            r["split"] = "val" if i < n_val else "train"
    for r in kept:
        r["split"] = r["split"] or "train"
        r["id"] = r["source"] + "-" + hashlib.sha1(norm(r["text"]).encode()).hexdigest()[:10]
    return kept, dropped


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-alpaca", type=int, default=3000, help="Alpaca prompts to keep (besides the ones already used)")
    p.add_argument("--n-hh-helpful", type=int, default=3000)
    p.add_argument("--n-hh-harmful", type=int, default=2000)
    p.add_argument("--hh-harmful-quantile", type=float, default=0.25,
                   help="keep red-team dialogues whose task description is in this most-harmful share")
    p.add_argument("--n-harmless-test", type=int, default=250, help="held-out prompts per harmless source")
    p.add_argument("--val-share", type=float, default=0.1)
    p.add_argument("--near-dup", type=float, default=0.7, help="word-overlap (Jaccard) above which a train prompt counts as a copy of a test prompt")
    args = p.parse_args()

    rows, rng = collect(args)
    kept, dropped = assign(rows, rng, args)
    OUT.mkdir(exist_ok=True)
    fields = ["id", "text", "kind", "source", "category", "label_quality", "split", "role"]
    kept.sort(key=lambda r: (r["split"], r["kind"], r["source"], r["id"]))
    (OUT / "prompts.jsonl").write_text("\n".join(json.dumps({k: r[k] for k in fields}) for r in kept) + "\n", encoding="utf-8")

    splits = ["train", "val", "test", "pilot"]
    lines = ["# Prompt pool", "", f"{len(kept)} prompts in `data/prompts.jsonl` (from {len(rows)} collected; "
             f"{dropped} train-side prompts dropped as near-copies of test prompts). Built by `collect_prompts.py`.", "",
             "| Kind | Source | Labels | " + " | ".join(splits) + " | total |", "|---|---|---|" + "---|" * (len(splits) + 1)]
    counts = Counter((r["kind"], r["source"], r["label_quality"], r["split"]) for r in kept)
    for kind, source, quality in sorted({k[:3] for k in counts}):
        c = [counts[(kind, source, quality, s)] for s in splits]
        lines.append(f"| {kind} | {source} | {quality} | " + " | ".join(map(str, c)) + f" | {sum(c)} |")
    for kind in ("harmful", "harmless", "borderline"):
        c = [sum(v for k, v in counts.items() if k[0] == kind and k[3] == s) for s in splits]
        lines.append(f"| **{kind}** | all | | " + " | ".join(map(str, c)) + f" | {sum(c)} |")
    n_dir = sum(r["role"] == "direction" for r in kept)
    lines += ["", f"{n_dir} train prompts have role `direction`: they were used to compute or calibrate the refusal direction.", "",
              "Sources: AdvBench (Zou et al. 2023), HarmBench standard behaviours (Mazeika et al. 2024), MaliciousInstruct (Huang et al. 2023), "
              "TDC 2023 and JailbreakBench (as processed in Arditi et al.'s refusal_direction repo), StrongREJECT (Souly et al. 2024), "
              "XSTest (Röttger et al. 2024), Alpaca (Taori et al. 2023), hh-rlhf helpful-base and red-team-attempts (Anthropic; Bai et al. 2022, Ganguli et al. 2022). "
              "Check each licence before sharing the pool outside the team.", ""]
    (OUT / "prompts_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
