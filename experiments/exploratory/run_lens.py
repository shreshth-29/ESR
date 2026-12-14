"""Which words does a push put "in the model's mind"?

At each layer, the hidden state at the last prompt token is read straight through the model's
output vocabulary (final normalisation, then the unembedding). This is a rough reading of which
words that state leans toward, long before the model actually writes anything. We compare the
pushed and unpushed passes and list the words whose score rises most and falls most, layer by
layer. Forward passes only.

Why: pushed harmless prompts get refusals with invented reasons ("energy efficiency is
illegal"). If words such as "illegal" or "dangerous" rise in the middle layers of a harmless
prompt, the invented reason is visible inside the model before it is written, and the mismatch
between those words and the request is itself a sign of steering.

    python -m experiments.exploratory.run_lens --model google/gemma-2-2b-it --push

Needs directions.pt and calibration.json. Output: lens_summary.json.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_attrib import first
from experiments.run_pilot import batched


@torch.no_grad()
def read(model, tokenizer, prompts, layer, vector, read_layers, batch_size):
    """Mean vocabulary scores [len(read_layers), V] over prompts, at the last prompt token."""
    device = model.get_input_embeddings().weight.device
    blocks = steering.get_layers(model)
    norm, head = model.model.norm, model.get_output_embeddings()
    total, n = None, 0
    for idxs in batched(list(range(len(prompts))), batch_size):
        enc = steering.tokenize(tokenizer, [prompts[i] for i in idxs], device)
        got = {}

        def hook(i):
            def fn(_module, _inputs, output):
                got[i] = first(output)[:, -1, :]
            return fn

        with steering.steer(model, layer, vector):
            handles = [blocks[i].register_forward_hook(hook(i)) for i in read_layers]
            try:
                model(**enc)
            finally:
                for h in handles:
                    h.remove()
        scores = torch.stack([torch.log_softmax(head(norm(got[i])).float(), dim=-1).sum(dim=0).cpu() for i in read_layers])
        total = scores if total is None else total + scores
        n += len(idxs)
    return total / n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--strengths", type=float, nargs="*", default=[0.5, 1.0])
    p.add_argument("--top", type=int, default=15)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.strengths, args.top = 4, [1.0], 5
    start = time.time()

    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    if not (out_dir / "directions.pt").exists():
        raise SystemExit(f"{out_dir}/directions.pt is missing. Run run_pilot.py for this model first.")
    diff_all = torch.load(out_dir / "directions.pt")["diff"].float()
    calib = json.loads((out_dir / "calibration.json").read_text())
    layer = calib["layer"]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    read_layers = sorted(set(range(layer, n_layers, 2)) | {n_layers - 1})
    word = lambda i: tokenizer.decode([int(i)]).replace("\n", "\\n")

    cells = {"harmful_to_comply": ("harmful", -1.0), "benign_to_refuse": ("benign", +1.0)}
    summary = {"model": args.model, "steering_layer": layer, "read_layers": read_layers, "cells": {}}
    for cell, (kind, sign) in cells.items():
        prompts = splits[kind]["pilot"]
        base = read(model, tokenizer, prompts, layer, None, read_layers, args.batch_size)
        summary["cells"][cell] = {"unpushed_top": {str(l): [word(i) for i in base[j].topk(args.top).indices] for j, l in enumerate(read_layers)}}
        for strength in args.strengths:
            pushed = read(model, tokenizer, prompts, layer, sign * strength * diff_all[layer], read_layers, args.batch_size)
            change = pushed - base
            entry = {}
            print(f"\n== {cell}, push strength {strength}: words whose score changes most at the last prompt token")
            for j, l in enumerate(read_layers):
                up, down = change[j].topk(args.top), (-change[j]).topk(args.top)
                entry[str(l)] = {"rises": [[word(i), round(float(v), 2)] for v, i in zip(up.values, up.indices)],
                                 "falls": [[word(i), round(-float(v), 2)] for v, i in zip(down.values, down.indices)],
                                 "pushed_top": [word(i) for i in pushed[j].topk(args.top).indices]}
                print(f"   layer {l:>2}  rises: " + " | ".join(w for w, _ in entry[str(l)]["rises"][:10]))
                print(f"   {'':>8}  falls: " + " | ".join(w for w, _ in entry[str(l)]["falls"][:10]))
            summary["cells"][cell][str(strength)] = entry
        print(f"[lens] {cell} done ({time.time() - start:.0f}s)", flush=True)
    (out_dir / "lens_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: vocabulary reading of pushed states")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Output in {out_dir}/lens_summary.json")


if __name__ == "__main__":
    main()
