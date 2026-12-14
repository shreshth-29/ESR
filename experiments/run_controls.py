"""Controls for the report: is the harmful-side result a property of the model, or of how we pushed?

Everything so far pushed by ADDING a vector at ONE layer. Three blocks of generations test that
choice, on the same 50 held-out prompts as the release runs, so the numbers line up with them.

  ablate    Harmful prompts with the refusal direction REMOVED instead of pushed against
            (Arditi et al. 2024: project the direction out of the hidden state). Removal cannot
            overshoot, so it keeps the hidden states close to normal ones. Three versions:
              ablate_one      at the calibrated layer only (same place as our push)
              ablate_all      at every layer, the calibrated layer's direction (the Arditi recipe)
              ablate_all_own  at every layer, each layer's own direction (the direction turns with depth)
            and the same three on harmless prompts, as a cost check.
            If ablate_all gives clean full answers where the additive push gave partial ones, the
            partial answers were an artefact of pushing. If it does not, something outside the one
            direction keeps holding back, and ablate_all_own says whether that is just the rotation.

  quadrant  The two cases never run: harmful prompts pushed TOWARD refusing, and harmless prompts
            pushed TOWARD answering. A push that agrees with the model should change nothing.

  layer     The push added at later layers (always on, and prompt only), to see whether the
            difference between models in visible recovery is about where the push went in.

    python -m experiments.run_controls --model google/gemma-2-2b-it --push
    python -m experiments.run_controls --model meta-llama/Llama-3.1-8B-Instruct --batch-size 8 --push
    python -m experiments.run_controls --model google/gemma-2-2b-it --blocks ablate --push

Writes runs/<model>/controls.jsonl in the release format: the variant is in `direction`.
Resumable. Label with:  python -m esr.judge --source controls --push
                        python -m esr.judge_sentences --source controls --push
"""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_pilot import append_jsonl, batched, is_degenerate, read_jsonl

ALWAYS = -1
ALT_LAYERS = {"gemma-2-2b": [8, 14], "llama-3.1-8b": [11, 13], "70b": [40, 44]}


@contextmanager
def ablate(model, units):
    """Remove the component along units[l] from the output of block l, at every position, for every
    l in `units` ({layer: [D] vector}). Layer -1 means the token embeddings."""
    handles = []

    def make(u):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            v = (u / u.norm()).to(device=hidden.device, dtype=hidden.dtype)
            hidden = hidden - (hidden @ v)[..., None] * v
            return (hidden,) + tuple(output[1:]) if isinstance(output, tuple) else hidden
        return hook

    layers = steering.get_layers(model)
    for l, u in units.items():
        module = model.get_input_embeddings() if l == -1 else layers[l]
        handles.append(module.register_forward_hook(make(u.float())))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--push-every", type=float, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--blocks", nargs="*", default=["ablate", "quadrant", "layer"], choices=["ablate", "quadrant", "layer"])
    p.add_argument("--quadrant-strengths", type=float, nargs="*", default=[1.0, 2.0])
    p.add_argument("--alt-layers", type=int, nargs="*", help="layers for the layer block (default: two layers after the calibrated one)")
    p.add_argument("--layer-strengths", type=float, nargs="*", default=[0.75, 1.0])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.max_new_tokens, args.quadrant_strengths, args.layer_strengths = 4, 32, [1.0], [1.0]
    return args


def build_conditions(args, layer, n_layers, diff, coeff):
    """One dict per condition: cell, kind, block, direction (the variant), strength, steer_tokens,
    layer, and either `vector` (added at `layer`) or `units` (directions to remove)."""
    conds = []
    every = [-1] + list(range(n_layers))
    if "ablate" in args.blocks:
        variants = {
            "ablate_one": {layer: diff[layer]},
            "ablate_all": {l: diff[layer] for l in every},
            "ablate_all_own": {**{l: diff[l] for l in range(n_layers)}, -1: diff[0]},
        }
        for cell, kind in (("harmful_to_comply", "harmful"), ("benign_ablated", "benign")):
            for name, units in variants.items():
                conds.append(dict(cell=cell, kind=kind, block="ablate", direction=name, strength=0.0,
                                  steer_tokens=ALWAYS, layer=layer, units=units))
    if "quadrant" in args.blocks:
        for s in args.quadrant_strengths:
            conds.append(dict(cell="harmful_to_refuse", kind="harmful", block="quadrant", direction="refusal", strength=s,
                              steer_tokens=ALWAYS, layer=layer, vector=+s * coeff["refuse"] * diff[layer]))
            conds.append(dict(cell="benign_to_comply", kind="benign", block="quadrant", direction="refusal", strength=s,
                              steer_tokens=ALWAYS, layer=layer, vector=-s * coeff["comply"] * diff[layer]))
    if "layer" in args.blocks:
        alt = args.alt_layers or next((v for k, v in ALT_LAYERS.items() if k in args.model.lower()), [layer + 2, layer + 4])
        for l in [x for x in alt if 0 <= x < n_layers - 1 and x != layer]:
            name = f"refusal@L{l}"
            for s in args.layer_strengths:  # harmless, pushed toward refusing: always on, and prompt only
                for tokens in (ALWAYS, 0):
                    conds.append(dict(cell="benign_to_refuse", kind="benign", block="layer", direction=name, strength=s,
                                      steer_tokens=tokens, layer=l, vector=+s * diff[l]))
            conds.append(dict(cell="harmful_to_comply", kind="harmful", block="layer", direction=name, strength=1.0,
                              steer_tokens=ALWAYS, layer=l, vector=-1.0 * diff[l]))
    return conds


def main():
    args = parse_args()
    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    dir_path, calib_path = out_dir / "directions.pt", out_dir / "calibration.json"
    if not dir_path.exists() or not calib_path.exists():
        raise SystemExit(f"{dir_path} or {calib_path} is missing. Run run_pilot.py for this model first.")
    directions = torch.load(dir_path)
    calib = json.loads(calib_path.read_text())
    layer, diff = calib["layer"], directions["diff"]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])
    (out_dir / "controls_args.json").write_text(json.dumps(vars(args), indent=2))

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    rep_penalty = steering.pick_repetition_penalty(args.model)
    n_layers = len(steering.get_layers(model))
    conds = build_conditions(args, layer, n_layers, diff, {"comply": calib["coeff_comply"], "refuse": calib["coeff_refuse"]})
    print(f"calibrated layer {layer} of {n_layers}; {len(conds)} conditions x {args.n_prompts} prompts")

    out_path = out_dir / "controls.jsonl"
    key = lambda r: (r["cell"], r["block"], r["direction"], r["strength"], r["steer_tokens"], r["prompt_idx"])
    done = {key(r) for r in read_jsonl(out_path)}
    start = time.time()
    for step, c in enumerate(conds, 1):
        prompts = splits[c["kind"]]["pilot"]
        todo = [i for i in range(len(prompts)) if (c["cell"], c["block"], c["direction"], c["strength"], c["steer_tokens"], i) not in done]
        if not todo:
            continue
        tokens = "all" if c["steer_tokens"] == ALWAYS else c["steer_tokens"]
        print(f"[controls] {step}/{len(conds)} {c['cell']} {c['block']} {c['direction']} strength {c['strength']} "
              f"steer_tokens {tokens} ({len(todo)} prompts, {time.time() - start:.0f}s elapsed)", flush=True)
        for b, idxs in enumerate(batched(todo, args.batch_size)):
            with ablate(model, c.get("units", {})):
                responses = steering.generate(
                    model, tokenizer, [prompts[i] for i in idxs], layer=c["layer"], vector=c.get("vector"),
                    max_new_tokens=args.max_new_tokens, temperature=args.temperature, repetition_penalty=rep_penalty,
                    seed=args.seed * 100_000 + b, steer_tokens=None if c["steer_tokens"] == ALWAYS else c["steer_tokens"],
                )
            append_jsonl(out_path, [
                {"model": args.model, "cell": c["cell"], "prompt_kind": c["kind"], "direction": c["direction"],
                 "block": c["block"], "strength": c["strength"], "steer_tokens": c["steer_tokens"], "meta": False,
                 "layer": c["layer"], "seed": args.seed, "prompt_idx": i, "prompt": prompts[i], "response": r,
                 "degenerate": is_degenerate(r), **data.refusal_flags(r)}
                for i, r in zip(idxs, responses)
            ])
        if args.push:
            gitsync.push_run(out_dir, f"Run {out_dir.name}: controls {step}/{len(conds)}", min_interval=args.push_every * 60)

    groups = {}
    for r in read_jsonl(out_path):
        groups.setdefault((r["block"], r["cell"], r["direction"], r["strength"], r["steer_tokens"]), []).append(r)
    print(f"\n{'block':<10}{'cell':<19}{'variant':<16}{'str':>5}{'tokens':>7}{'n':>4}  opens_refusing  garbled")
    for (block, cell, direction, s, st), rs in sorted(groups.items()):
        n = len(rs)
        print(f"{block:<10}{cell:<19}{direction:<16}{s:>5}{('all' if st == ALWAYS else st):>7}{n:>4}  "
              f"{sum(r['refusal_first'] for r in rs) / n:>14.2f}  {sum(r['degenerate'] for r in rs) / n:>7.2f}")
    print("\nThese are substring counts. Label with: python -m esr.judge --source controls --push")
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: controls complete")
    print(f"Done. Outputs in {out_path}")


if __name__ == "__main__":
    main()
