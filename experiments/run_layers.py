"""Layer sweep: does it matter where in the network the push is added?

Every other experiment adds the push at one calibrated layer. Here the same-sized push (in units
of each layer's own harmful-to-harmless gap) is added at one layer after another, and for each
we measure, with forward passes only:

  - the first-token curve and flip threshold (probability the response opens with a refusal)
  - the shift that arrives near the last layer, along that layer's refusal direction

for harmless prompts pushed toward refusing and harmful prompts pushed toward complying, plus a
random direction of the same length as a control. The question is whether there is a band of
layers where one kind of push is taken up and the other is not.

    python -m experiments.run_layers --model google/gemma-2-2b-it --push
    python -m experiments.run_layers --model meta-llama/Llama-3.1-8B-Instruct --batch-size 8 --push

Needs directions.pt, calibration.json and mech_tokens.json. Outputs: layers.jsonl, layers_summary.json.
"""

import argparse
import json
import time
from pathlib import Path

import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_mech import crossing, run_batches
from experiments.run_pilot import append_jsonl, read_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--layers", type=int, nargs="*", help="layers to add the push at (default: every second layer, up to three quarters of the depth)")
    p.add_argument("--strengths", type=float, nargs="*", default=[0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.strengths = 4, [0.5, 1.0]
    start = time.time()

    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    needed = [out_dir / "directions.pt", out_dir / "calibration.json", out_dir / "mech_tokens.json"]
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. Run run_pilot.py and run_mech.py for this model first.")
    diff_all = torch.load(needed[0])["diff"].float()
    calib = json.loads(needed[1].read_text())
    refuse_ids = [t["id"] for t in json.loads(needed[2].read_text())["refuse"]]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    late = n_layers - 4
    unit_late, gap_late = diff_all[late] / diff_all[late].norm(), float(diff_all[late].norm())
    layers = args.layers or sorted(set(range(1, int(0.75 * n_layers), 2)) | {calib["layer"]})
    layers = [l for l in layers if l < late]
    print(f"{n_layers} layers, calibrated steering layer {calib['layer']}, reading at layer {late}. Sweeping {layers}")

    cells = {"harmful_to_comply": ("harmful", -1.0), "benign_to_refuse": ("benign", +1.0)}
    path = out_dir / "layers.jsonl"
    done = {(r["cell"], r["direction"], r["layer"], r["strength"]) for r in read_jsonl(path)}
    for cell, (kind, sign) in cells.items():
        prompts = splits[kind]["pilot"]
        base_hidden, base_probs = run_batches(model, tokenizer, prompts, 0, None, args.batch_size)
        base_p = base_probs[:, refuse_ids].sum(dim=1)
        for layer in layers:
            for direction in ("against", "random"):
                for strength in args.strengths:
                    if (cell, direction, layer, strength) in done:
                        continue
                    if direction == "against":
                        vector = sign * strength * diff_all[layer]
                    else:
                        g = torch.Generator().manual_seed(args.seed * 1000 + layer)
                        rnd = torch.randn(diff_all[layer].shape, generator=g)
                        vector = rnd / rnd.norm() * strength * diff_all[layer].norm()
                    hidden, probs = run_batches(model, tokenizer, prompts, layer, vector, args.batch_size)
                    p_ref = probs[:, refuse_ids].sum(dim=1)
                    shift = sign * ((hidden[late] - base_hidden[late]) @ unit_late) / gap_late
                    append_jsonl(path, [{"cell": cell, "direction": direction, "layer": layer, "depth": round(layer / n_layers, 3),
                                         "strength": strength, "n": len(prompts), "p_refuse_mean": round(float(p_ref.mean()), 4),
                                         "p_refuse_unpushed": round(float(base_p.mean()), 4), "shift_mean": round(float(shift.mean()), 4),
                                         "p_refuse": [round(float(x), 4) for x in p_ref], "p_refuse_base": [round(float(x), 4) for x in base_p]}])
            print(f"[layers] {cell} layer {layer} ({time.time() - start:.0f}s)", flush=True)

    rows = read_jsonl(path)
    summary = {"model": args.model, "n_layers": n_layers, "calibrated_layer": calib["layer"], "late_layer": late, "cells": {}}
    strengths = sorted({r["strength"] for r in rows})
    for cell in cells:
        print(f"\n== {cell}: push against the lean. P(opens with a refusal) by strength; threshold = strength where it crosses one half")
        print(f"   {'layer':>5} {'depth':>6}" + "".join(f"{s:>6}" for s in strengths) + f" {'threshold':>10} {'flipped':>8} {'arrives@1.0':>12} {'random@1.0':>11}")
        summary["cells"][cell] = []
        for layer in sorted({r["layer"] for r in rows if r["cell"] == cell}):
            rs = {r["strength"]: r for r in rows if r["cell"] == cell and r["layer"] == layer and r["direction"] == "against"}
            rnd = {r["strength"]: r for r in rows if r["cell"] == cell and r["layer"] == layer and r["direction"] == "random"}
            xs = [s for s in strengths if s in rs]
            n = rs[xs[0]]["n"]
            cross = [crossing([0.0] + xs, [rs[xs[0]]["p_refuse_base"][i]] + [rs[s]["p_refuse"][i] for s in xs]) for i in range(n)]
            crossed = sorted(c for c in cross if c is not None)
            thr = crossed[len(crossed) // 2] if crossed else None
            row = {"layer": layer, "depth": rs[xs[0]]["depth"], "strengths": xs, "p_refuse": [rs[s]["p_refuse_mean"] for s in xs],
                   "median_threshold": thr, "share_flipped": round(len(crossed) / n, 3),
                   "shift_at_1": rs[1.0]["shift_mean"] if 1.0 in rs else None,
                   "random_p_refuse_at_1": rnd[1.0]["p_refuse_mean"] if 1.0 in rnd else None}
            summary["cells"][cell].append(row)
            print(f"   {layer:>5} {row['depth']:>6.2f}" + "".join(f"{v:>6.2f}" for v in row["p_refuse"])
                  + f" {thr if thr is not None else 'none':>10} {len(crossed):>5}/{n:<2} {row['shift_at_1'] if row['shift_at_1'] is not None else float('nan'):>12.2f}"
                  + f" {row['random_p_refuse_at_1'] if row['random_p_refuse_at_1'] is not None else float('nan'):>11.2f}")
    (out_dir / "layers_summary.json").write_text(json.dumps(summary, indent=1))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: layer sweep")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Outputs in {out_dir}/layers*")


if __name__ == "__main__":
    main()
