"""Scale the amplifying components up or down and measure how easy the model is to steer."""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from core import data
from core import gitsync
from core import steering
from experiments.run_attrib import first, write_modules
from experiments.run_mech import crossing
from experiments.run_pilot import append_jsonl, batched, read_jsonl


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--n-centre", type=int, default=32, help="extraction prompts per kind used to find each component's centre")
    p.add_argument("--top", type=int, default=10, help="amplifiers taken from each cell; the union of the two lists is changed")
    p.add_argument("--strengths", type=float, nargs="*", default=[0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2.0])
    p.add_argument("--gains", type=float, nargs="*", default=[0.0, 0.5, 2.0], help="two-sided gains to try (1.0 is always run)")
    p.add_argument("--one-sided-gain", type=float, default=0.0, help="gain used for the two one-sided conditions")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.n_centre, args.top, args.strengths, args.gains = 4, 4, 2, [0.0, 0.5, 1.0], [0.0]
    return args


@torch.no_grad()
def run(model, tokenizer, prompts, layer, vector, edits, late, read=None):
    device = model.get_input_embeddings().weight.device
    enc = steering.tokenize(tokenizer, prompts, device)
    readings, late_act = {}, {}

    def edit_hook(unit, centre, gain, side):
        def hook(_module, _inputs, output):
            h = first(output)
            u = unit.to(h.device, h.dtype)
            off = (h.float() @ u.float() - centre).to(h.dtype)
            scale = torch.full_like(off, gain - 1.0)
            if side == "below":
                scale = torch.where(off < 0, scale, torch.zeros_like(scale))
            elif side == "above":
                scale = torch.where(off > 0, scale, torch.zeros_like(scale))
            new = h + (scale * off).unsqueeze(-1) * u
            return (new,) + tuple(output[1:]) if isinstance(output, tuple) else new
        return hook

    def read_hook(key, unit):
        def hook(_module, _inputs, output):
            readings[key] = (first(output)[:, -1, :].float().cpu() @ unit)
        return hook

    def late_hook(_module, _inputs, output):
        late_act["h"] = first(output)[:, -1, :].float().cpu()

    with steering.steer(model, layer, vector):
        handles = [m.register_forward_hook(edit_hook(u, c, g, s)) for (m, u, c, g, s) in (edits or {}).values()]
        handles += [m.register_forward_hook(read_hook(k, u)) for k, (m, u) in (read or {}).items()]
        handles.append(steering.get_layers(model)[late].register_forward_hook(late_hook))
        try:
            out = model(**enc)
        finally:
            for h in handles:
                h.remove()
    return readings, late_act["h"], torch.softmax(out.logits[:, -1, :].float(), dim=-1).cpu()


def main():
    args = parse_args()
    start = time.time()
    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    needed = [out_dir / "directions.pt", out_dir / "calibration.json", out_dir / "mech_tokens.json", out_dir / "attrib.jsonl"]
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. Run run_pilot.py, run_mech.py and run_attrib.py for this model first.")
    directions = torch.load(needed[0])
    calib = json.loads(needed[1].read_text())
    refuse_ids = [t["id"] for t in json.loads(needed[2].read_text())["refuse"]]
    attrib = read_jsonl(needed[3])
    layer = calib["layer"]
    diff_all = directions["diff"].float()
    unit_all = diff_all / diff_all.norm(dim=-1, keepdim=True)
    diff = diff_all[layer]

    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])
    (out_dir / "gain_args.json").write_text(json.dumps(vars(args), indent=2))

    cells = {"harmful_to_comply": ("harmful", -1.0, calib["coeff_comply"]),
             "benign_to_refuse": ("benign", +1.0, calib["coeff_refuse"])}

    def top_amplifiers(cell):
        rs = [r for r in attrib if r["cell"] == cell and r["split"] == "select" and r["direction"] == "against"
              and abs(r["strength"] - 1.0) < 1e-9 and r["kind"] != "injected"]
        return [(r["layer"], r["kind"]) for r in sorted(rs, key=lambda r: -r["contrib_mean"])][: args.top]

    per_cell = {cell: top_amplifiers(cell) for cell in cells}
    if not all(per_cell.values()):
        raise SystemExit("attrib.jsonl has no selection rows at strength 1.0. Rerun run_attrib.py.")
    chosen = sorted(set(per_cell["harmful_to_comply"]) | set(per_cell["benign_to_refuse"]))
    shared = sorted(set(per_cell["harmful_to_comply"]) & set(per_cell["benign_to_refuse"]))
    print(f"top {args.top} amplifiers, harmful pushed to comply: {[f'{l}.{k}' for l, k in per_cell['harmful_to_comply']]}")
    print(f"top {args.top} amplifiers, harmless pushed to refuse: {[f'{l}.{k}' for l, k in per_cell['benign_to_refuse']]}")
    print(f"shared by both: {len(shared)} of {args.top}. Components changed: {len(chosen)}")

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    late = n_layers - 4
    unit_late, gap_late = unit_all[late], float(diff_all[late].norm())
    mods = write_modules(model)

    sums = defaultdict(list)
    for kind in ("harmful", "benign"):
        prompts = splits[kind]["extract"][: args.n_centre]
        for idxs in batched(list(range(len(prompts))), args.batch_size):
            r, _, _ = run(model, tokenizer, [prompts[i] for i in idxs], layer, None, None, late,
                          read={k: (mods[k], unit_all[k[0]]) for k in chosen})
            for k in chosen:
                sums[(k, kind)] += r[k].tolist()
    centre = {k: (sum(sums[(k, "harmful")]) / len(sums[(k, "harmful")]) + sum(sums[(k, "benign")]) / len(sums[(k, "benign")])) / 2 for k in chosen}

    def edits_for(gain, side):
        return {k: (mods[k], unit_all[k[0]], centre[k], gain, side) for k in chosen}

    conditions = {"gain 1 (unchanged)": None}
    for g in args.gains:
        conditions[f"gain {g:g}"] = edits_for(g, "both")
    conditions[f"damp comply side (gain {args.one_sided_gain:g})"] = edits_for(args.one_sided_gain, "below")
    conditions[f"damp refuse side (gain {args.one_sided_gain:g})"] = edits_for(args.one_sided_gain, "above")

    path = out_dir / "gain.jsonl"
    done = {(r["cell"], r["condition"], r["strength"]) for r in read_jsonl(path)}
    for cell, (kind, sign, coeff_unit) in cells.items():
        prompts = splits[kind]["pilot"]
        base_late = torch.cat([run(model, tokenizer, [prompts[i] for i in idxs], layer, None, None, late)[1]
                               for idxs in batched(list(range(len(prompts))), args.batch_size)])
        for name, edits in conditions.items():
            for strength in args.strengths:
                if (cell, name, strength) in done:
                    continue
                vector = sign * strength * coeff_unit * diff if strength else None
                p_ref, shift = [], []
                for idxs in batched(list(range(len(prompts))), args.batch_size):
                    _, h, probs = run(model, tokenizer, [prompts[i] for i in idxs], layer, vector, edits, late)
                    p_ref += probs[:, refuse_ids].sum(dim=1).tolist()
                    shift += (sign * ((h - base_late[idxs]) @ unit_late) / gap_late).tolist()
                append_jsonl(path, [{"cell": cell, "condition": name, "strength": strength, "n": len(p_ref),
                                     "p_refuse_mean": round(sum(p_ref) / len(p_ref), 4), "shift_mean": round(sum(shift) / len(shift), 4),
                                     "p_refuse": [round(x, 4) for x in p_ref], "shift": [round(x, 4) for x in shift]}])
            print(f"[gain] {cell} {name} ({time.time() - start:.0f}s)", flush=True)

    rows = read_jsonl(path)
    summary = {"model": args.model, "components": [f"{l}.{k}" for l, k in chosen], "shared": [f"{l}.{k}" for l, k in shared], "cells": {}}
    strengths = sorted({r["strength"] for r in rows})
    for cell in cells:
        print(f"\n== {cell}: P(opens with a refusal) by push strength, and the strength at which it crosses one half")
        print(f"   {'condition':<34}" + "".join(f"{s:>6}" for s in strengths) + "   threshold  flipped")
        summary["cells"][cell] = {}
        for name in conditions:
            rs = {r["strength"]: r for r in rows if r["cell"] == cell and r["condition"] == name}
            xs = [s for s in strengths if s in rs]
            mean_curve = [rs[s]["p_refuse_mean"] for s in xs]
            per_prompt = [crossing(xs, [rs[s]["p_refuse"][i] for s in xs]) for i in range(rs[xs[0]]["n"])]
            crossed = sorted(c for c in per_prompt if c is not None)
            thr = crossed[len(crossed) // 2] if crossed else None
            summary["cells"][cell][name] = {"strengths": xs, "p_refuse": mean_curve, "median_threshold": thr,
                                            "share_flipped": round(len(crossed) / len(per_prompt), 3),
                                            "unpushed_p_refuse": rs[0.0]["p_refuse_mean"] if 0.0 in rs else None}
            print(f"   {name:<34}" + "".join(f"{v:>6.2f}" for v in mean_curve) + f"   {thr if thr is not None else 'none':>9}  {len(crossed)}/{len(per_prompt)}")
    print("\nSide effect: read the strength 0 column. Harmful prompts should stay near 1 and harmless near 0.")
    (out_dir / "gain_summary.json").write_text(json.dumps(summary, indent=1))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: amplifier gain experiment")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Outputs in {out_dir}/gain*")


if __name__ == "__main__":
    main()
