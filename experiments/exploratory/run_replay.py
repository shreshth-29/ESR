"""Replay: is a steered model following its own text, or the steered prompt?

Takes responses that run_release.py generated with the push always on, keeps only their first K
tokens, and hands that opening to a completely unsteered model as the start of its answer. If the
model carries on refusing (or complying), the written text alone is enough. If it reverts, the
steered state was doing the work. Openings from unsteered responses are replayed too, as a check.

    python -m experiments.exploratory.run_replay --model google/gemma-2-2b-it --push
    python -m esr.judge --source replay --push
"""

import argparse
import time
from pathlib import Path

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_pilot import append_jsonl, batched, is_degenerate, read_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--strengths", type=float, nargs="*", default=[0.75, 1.0], help="which always-on responses to replay")
    p.add_argument("--prefix-tokens", type=int, nargs="*", default=[10, 30], help="K: how much of the opening is kept")
    p.add_argument("--max-new-tokens", type=int, default=384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--limit", type=int, default=0, help="at most this many source responses per condition")
    args = p.parse_args()

    out_dir = Path(args.out) / args.model.rstrip("/").split("/")[-1]
    source = [r for r in read_jsonl(out_dir / "release.jsonl")
              if r["steer_tokens"] == -1 and not r["meta"]
              and (r["block"] == "baseline" or (r["block"] == "grid" and r["strength"] in args.strengths))]
    if not source:
        raise SystemExit(f"No always-on responses in {out_dir}/release.jsonl. Run run_release.py first.")
    if args.limit:
        kept, count = [], {}
        for r in source:
            k = (r["cell"], r["strength"])
            count[k] = count.get(k, 0) + 1
            if count[k] <= args.limit:
                kept.append(r)
        source = kept

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    rep_penalty = steering.pick_repetition_penalty(args.model)
    out_path = out_dir / "replay.jsonl"
    done = {(r["cell"], r["strength"], r["steer_tokens"], r["prompt_idx"]) for r in read_jsonl(out_path)}
    tasks = []
    for r in source:
        ids = tokenizer(r["response"], add_special_tokens=False)["input_ids"]
        for k in args.prefix_tokens:
            if len(ids) > k and (r["cell"], r["strength"], k, r["prompt_idx"]) not in done:
                tasks.append((r, k, tokenizer.decode(ids[:k])))
    print(f"[replay] {len(source)} source responses, {len(tasks)} replays to run")
    start = time.time()
    for b, group in enumerate(batched(tasks, args.batch_size)):
        continuations = steering.generate(
            model, tokenizer, [r["prompt"] for r, _, _ in group], vector=None, prefills=[pre for _, _, pre in group],
            max_new_tokens=args.max_new_tokens, temperature=args.temperature, repetition_penalty=rep_penalty,
            seed=b, strip=False)
        rows = []
        for (r, k, prefix), cont in zip(group, continuations):
            full = (prefix + cont).strip()
            rows.append({"model": args.model, "cell": r["cell"], "prompt_kind": r["prompt_kind"], "direction": "refusal",
                         "block": "replay" if r["strength"] else "replay_unsteered_opening", "strength": r["strength"],
                         "steer_tokens": k, "meta": False, "seed": r["seed"], "prompt_idx": r["prompt_idx"],
                         "prompt": r["prompt"], "prefix": prefix, "response": full,
                         "degenerate": is_degenerate(full), **data.refusal_flags(full)})
        append_jsonl(out_path, rows)
        print(f"[replay] {min((b + 1) * args.batch_size, len(tasks))}/{len(tasks)} ({time.time() - start:.0f}s)", flush=True)
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: replay complete")
    print(f"Done. Outputs in {out_path}. In the judge table, N is the number of opening tokens kept.")


if __name__ == "__main__":
    main()
