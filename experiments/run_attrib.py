"""Which parts of the network turn a push into a full-sized signal?

run_mech.py showed that a small push along the refusal direction arrives near the last layer as
almost nothing, while a large one arrives as a full harmful-to-harmless gap. The vector we add
cannot explain either on its own: the gap grows several-fold between the steering layer and the
late layers and the refusal direction rotates, so the added vector by itself is worth only a
few percent of a late-layer gap. Nearly everything that arrives is written by the components in
between. This script finds which ones. Forward passes over the prompt only: no generation, no judge.

A transformer block adds two things to the running activation: what its attention writes and
what its MLP writes. So the shift that arrives at a late layer splits exactly into

    shift at the late layer = the injected vector itself
                            + the change in every attention write and MLP write in between

each measured along the late layer's refusal direction, in units of that layer's gap between
harmful and harmless prompts, and signed so that positive means "in the direction of the push".

Part 1, attribution. For every attention and MLP write after the steering layer: how much does
it change when the push is on? A positive number is a component that carries or amplifies the
push (an amplifier). A negative number is one that writes against it.

Part 2, freezing. Rerun the pushed pass with chosen components held at exactly what they wrote
without the push, and see what arrives at the late layer and what the first token does:
    window k        every component in the k layers after the steering layer
    attn / mlp      only the attention writes, or only the MLP writes, in the widest window
    top n           the n components that write most against a small push (chosen on the
                    extraction prompts, not the test prompts)
    random n        n random components from the same layers, as a control
Freezing a window stops everything in it from reacting to the push, so the push passes through
that window as the bare added vector. If the push then arrives as almost nothing, the frozen
components were the ones building it up.

    python -m experiments.run_attrib --model google/gemma-2-2b-it --push
    python -m experiments.run_attrib --model meta-llama/Llama-3.1-8B-Instruct --batch-size 8 --push
    python -m experiments.run_attrib --model google/gemma-2-2b-it --smoke

Needs runs/<model>/directions.pt, calibration.json (run_pilot.py) and mech_tokens.json (run_mech.py).
Outputs in runs/<model>/: attrib.jsonl (part 1), attrib_freeze.jsonl (part 2), attrib_summary.json.
"""

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_pilot import append_jsonl, batched, read_jsonl


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50, help="test prompts per cell, the same ones run_mech.py uses")
    p.add_argument("--n-select", type=int, default=32, help="extraction prompts per cell used to pick the top components")
    p.add_argument("--attrib-strengths", type=float, nargs="*", default=[0.3, 1.0])
    p.add_argument("--freeze-strengths", type=float, nargs="*", default=[0.2, 0.3, 0.5, 0.7, 1.0])
    p.add_argument("--select-strength", type=float, default=0.3, help="the push strength at which opposers are ranked (amplifiers are ranked at 1.0)")
    p.add_argument("--windows", type=int, nargs="*", default=[2, 4, 6], help="freeze every component in the k layers after the steering layer")
    p.add_argument("--top", type=int, nargs="*", default=[5, 10], help="freeze the n strongest amplifiers, and the n components that most oppose a small push")
    p.add_argument("--n-random", type=int, default=2, help="random control sets, each the size of the largest --top")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.n_select, args.windows, args.top, args.n_random = 4, 4, [1, 2], [2], 1
        args.freeze_strengths = [0.3, 1.0]
    return args


def write_modules(model):
    """For every block, the two modules whose output is added to the running activation.

    Llama-style blocks add the attention and MLP outputs directly. Gemma-2 blocks pass each
    through a normalisation first, so there the normalisation's output is what gets added.
    Returns {(layer, "attn" | "mlp"): module}.
    """
    out = {}
    for i, block in enumerate(steering.get_layers(model)):
        gemma2 = hasattr(block, "pre_feedforward_layernorm")
        out[(i, "attn")] = block.post_attention_layernorm if gemma2 else block.self_attn
        out[(i, "mlp")] = block.post_feedforward_layernorm if gemma2 else block.mlp
    return out


def first(output):
    return output[0] if isinstance(output, tuple) else output


@torch.no_grad()
def run(model, tokenizer, prompts, layer, vector, comps, late, frozen=None, keep_full=False):
    """One pass over a batch of prompts.

    comps: {(layer, kind): module} to read. frozen: {(layer, kind): tensor [B, T, D]} to hold fixed.
    Returns writes {(layer, kind): [B, D]} at the last token (or the full [B, T, D] on the GPU when
    keep_full is set), the activation after block `late` at the last token [B, D], and the
    next-token probabilities [B, V].
    """
    device = model.get_input_embeddings().weight.device
    enc = steering.tokenize(tokenizer, prompts, device)
    blocks = steering.get_layers(model)
    writes, late_act = {}, {}
    frozen = frozen or {}

    def comp_hook(key):
        def hook(_module, _inputs, output):
            if key in frozen:  # hold this component at what it wrote without the push
                fixed = frozen[key].to(first(output).dtype)
                writes[key] = fixed if keep_full else fixed[:, -1, :].float().cpu()
                return (fixed,) + tuple(output[1:]) if isinstance(output, tuple) else fixed
            h = first(output)
            writes[key] = h if keep_full else h[:, -1, :].float().cpu()
        return hook

    def late_hook(_module, _inputs, output):
        late_act["h"] = first(output)[:, -1, :].float().cpu()

    with steering.steer(model, layer, vector):
        handles = [m.register_forward_hook(comp_hook(k)) for k, m in comps.items()]
        handles.append(blocks[late].register_forward_hook(late_hook))
        try:
            out = model(**enc)
        finally:
            for h in handles:
                h.remove()
    probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1).cpu()
    return writes, late_act["h"], probs


def main():
    args = parse_args()
    start = time.time()
    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    needed = [out_dir / "directions.pt", out_dir / "calibration.json", out_dir / "mech_tokens.json"]
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. Run run_pilot.py and run_mech.py for this model first.")
    directions = torch.load(needed[0])
    calib = json.loads(needed[1].read_text())
    tokens = json.loads(needed[2].read_text())
    refuse_ids = [t["id"] for t in tokens["refuse"]]
    layer = calib["layer"]
    diff_all = directions["diff"].float()
    diff = diff_all[layer]

    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])
    (out_dir / "attrib_args.json").write_text(json.dumps(vars(args), indent=2))

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    late = n_layers - 4  # the layer run_mech.py and plot_mech.py call "near the last layer"
    unit_late = diff_all[late] / diff_all[late].norm()
    gap_late = float(diff_all[late].norm())
    all_mods = write_modules(model)
    comps = {k: m for k, m in all_mods.items() if layer < k[0] <= late}  # everything between the push and the reading
    keys = sorted(comps)
    if not keys:
        raise SystemExit(f"The steering layer ({layer}) is not before the reading layer ({late}): nothing to attribute.")
    print(f"push at layer {layer}, read at layer {late} of {n_layers}: {len(keys)} components in between")

    cells = {"harmful_to_comply": ("harmful", -1.0, calib["coeff_comply"]),
             "benign_to_refuse": ("benign", +1.0, calib["coeff_refuse"])}

    def shift_of(delta, sign):  # [.., D] -> shift along the late refusal direction, in gap units, in the push direction
        return sign * (delta @ unit_late) / gap_late

    # ---- Part 1: attribution -------------------------------------------------------------
    attrib_path = out_dir / "attrib.jsonl"
    done = {(r["cell"], r["split"], r["direction"], r["strength"]) for r in read_jsonl(attrib_path)}
    for cell, (kind, sign, coeff_unit) in cells.items():
        for split, prompts in (("select", splits[kind]["extract"][: args.n_select]), ("test", splits[kind]["pilot"])):
            strengths = sorted(set(args.attrib_strengths) | {args.select_strength}) if split == "select" else args.attrib_strengths
            for direction in (["against"] if split == "select" else ["against", "with"]):
                for strength in strengths:
                    if (cell, split, direction, strength) in done:
                        continue
                    push_sign = sign if direction == "against" else -sign
                    vector = push_sign * strength * coeff_unit * diff
                    per_comp, total, check = defaultdict(list), [], []
                    for idxs in batched(list(range(len(prompts))), args.batch_size):
                        batch = [prompts[i] for i in idxs]
                        w0, h0, _ = run(model, tokenizer, batch, layer, None, comps, late)
                        w1, h1, _ = run(model, tokenizer, batch, layer, vector, comps, late)
                        arrived = shift_of(h1 - h0, push_sign)
                        parts = float(shift_of(vector, push_sign)) + sum(shift_of(w1[k] - w0[k], push_sign) for k in keys)
                        total += arrived.tolist()
                        check += (arrived - parts).abs().tolist()
                        for k in keys:
                            per_comp[k] += shift_of(w1[k] - w0[k], push_sign).tolist()
                    t = torch.tensor
                    rows = [{"cell": cell, "split": split, "direction": direction, "strength": strength, "layer": k[0], "kind": k[1],
                             "contrib_mean": round(float(t(per_comp[k]).mean()), 5), "contrib_std": round(float(t(per_comp[k]).std()), 5)} for k in keys]
                    rows.append({"cell": cell, "split": split, "direction": direction, "strength": strength, "layer": layer, "kind": "injected",
                                 "contrib_mean": round(float(shift_of(vector, push_sign)), 5), "contrib_std": 0.0,
                                 "arrived_mean": round(float(t(total).mean()), 5), "sum_check_max_error": round(max(check), 5)})
                    append_jsonl(attrib_path, rows)
                    print(f"[attrib] {cell} {split} {direction} s={strength}: arrives {float(t(total).mean()):+.3f} "
                          f"(injected {float(shift_of(vector, push_sign)):+.3f}, parts add up to within {max(check):.4f})", flush=True)

    attrib = read_jsonl(attrib_path)

    def ranked(cell):  # components that write most against a small push first, from the extraction prompts
        rs = [r for r in attrib if r["cell"] == cell and r["split"] == "select" and r["direction"] == "against"
              and abs(r["strength"] - args.select_strength) < 1e-9 and r["kind"] != "injected"]
        return [(r["layer"], r["kind"]) for r in sorted(rs, key=lambda r: r["contrib_mean"])]

    def amplifiers(cell):  # the components that build a full-strength push up the most, from the extraction prompts
        rs = [r for r in attrib if r["cell"] == cell and r["split"] == "select" and r["direction"] == "against"
              and abs(r["strength"] - 1.0) < 1e-9 and r["kind"] != "injected"]
        return [(r["layer"], r["kind"]) for r in sorted(rs, key=lambda r: -r["contrib_mean"])]

    # ---- Part 2: freezing ----------------------------------------------------------------
    freeze_path = out_dir / "attrib_freeze.jsonl"
    done = {(r["cell"], r["condition"], r["strength"]) for r in read_jsonl(freeze_path)}
    rng = random.Random(args.seed)
    widest = max(args.windows)
    for cell, (kind, sign, coeff_unit) in cells.items():
        order = ranked(cell)
        conditions = {"none": []}
        for k in args.windows:
            conditions[f"window {k}"] = [c for c in keys if c[0] <= layer + k]
        conditions[f"attn only, window {widest}"] = [c for c in keys if c[0] <= layer + widest and c[1] == "attn"]
        conditions[f"mlp only, window {widest}"] = [c for c in keys if c[0] <= layer + widest and c[1] == "mlp"]
        for n in args.top:
            conditions[f"top {n} amplifiers"] = amplifiers(cell)[:n]
            conditions[f"top {n} opposers"] = order[:n]
        for s in range(args.n_random):
            conditions[f"random {max(args.top)} (set {s + 1})"] = rng.sample(keys, min(max(args.top), len(keys)))
        prompts = splits[kind]["pilot"]
        results = defaultdict(lambda: {"shift": [], "p_refuse": []})
        todo = [(name, s) for name in conditions for s in args.freeze_strengths if (cell, name, s) not in done]
        if not todo:
            continue
        need = sorted({c for name, _ in todo for c in conditions[name]})
        for b, idxs in enumerate(batched(list(range(len(prompts))), args.batch_size), 1):
            batch = [prompts[i] for i in idxs]
            # What every component we may freeze writes without the push, at every position, kept on the GPU.
            base_w, h0, _ = run(model, tokenizer, batch, layer, None, {k: comps[k] for k in need}, late, keep_full=True)
            for name, strength in todo:
                vector = sign * strength * coeff_unit * diff
                frozen = {k: base_w[k] for k in conditions[name]}
                _, h1, probs = run(model, tokenizer, batch, layer, vector, {k: comps[k] for k in conditions[name]}, late, frozen=frozen)
                results[(name, strength)]["shift"] += shift_of(h1 - h0, sign).tolist()
                results[(name, strength)]["p_refuse"] += probs[:, refuse_ids].sum(dim=1).tolist()
            del base_w
            print(f"[freeze] {cell} batch {b} ({time.time() - start:.0f}s)", flush=True)
        append_jsonl(freeze_path, [
            {"cell": cell, "condition": name, "strength": strength, "n": len(v["shift"]), "n_frozen": len(conditions[name]),
             "frozen": [f"{l}.{k}" for l, k in conditions[name]], "shift_mean": round(sum(v["shift"]) / len(v["shift"]), 4),
             "p_refuse_mean": round(sum(v["p_refuse"]) / len(v["p_refuse"]), 4),
             "shift": [round(x, 4) for x in v["shift"]], "p_refuse": [round(x, 4) for x in v["p_refuse"]]}
            for (name, strength), v in results.items()])

    # ---- Summary ---------------------------------------------------------------------------
    freeze = read_jsonl(freeze_path)
    summary = {"model": args.model, "steering_layer": layer, "late_layer": late, "select_strength": args.select_strength, "cells": {}}
    for cell in cells:
        test = [r for r in attrib if r["cell"] == cell and r["split"] == "test" and r["direction"] == "against" and r["kind"] != "injected"]
        print(f"\n== {cell}: change in each component's write, push against the lean (gap = 1, positive = builds the push up)")
        by_strength = defaultdict(list)
        for r in test:
            by_strength[r["strength"]].append(r)
        info = {"top_amplifiers_from_selection": [f"{l}.{k}" for l, k in amplifiers(cell)[: max(args.top)]],
                "top_opposers_from_selection": [f"{l}.{k}" for l, k in ranked(cell)[: max(args.top)]], "attribution": {}, "freeze": {}}
        for strength, rs in sorted(by_strength.items()):
            inj = next(r for r in attrib if r["cell"] == cell and r["split"] == "test" and r["direction"] == "against"
                       and r["kind"] == "injected" and r["strength"] == strength)
            worst = sorted(rs, key=lambda r: r["contrib_mean"])[:6]
            best = sorted(rs, key=lambda r: -r["contrib_mean"])[:6]
            by_layer = defaultdict(float)
            for r in rs:
                by_layer[r["layer"]] += r["contrib_mean"]
            info["attribution"][str(strength)] = {
                "injected": inj["contrib_mean"], "arrived": inj["arrived_mean"],
                "attn_total": round(sum(r["contrib_mean"] for r in rs if r["kind"] == "attn"), 4),
                "mlp_total": round(sum(r["contrib_mean"] for r in rs if r["kind"] == "mlp"), 4),
                "by_layer": {str(l): round(v, 4) for l, v in sorted(by_layer.items())},
                "strongest_opposers": [[f"{r['layer']}.{r['kind']}", r["contrib_mean"]] for r in worst],
                "strongest_carriers": [[f"{r['layer']}.{r['kind']}", r["contrib_mean"]] for r in best]}
            a = info["attribution"][str(strength)]
            print(f"  strength {strength}: injected {a['injected']:+.3f}, arrives {a['arrived']:+.3f} | all attention {a['attn_total']:+.3f}, all MLP {a['mlp_total']:+.3f}")
            print("    strongest amplifiers: " + ", ".join(f"{n} {v:+.3f}" for n, v in a["strongest_carriers"]))
            print("    strongest opposers:   " + ", ".join(f"{n} {v:+.3f}" for n, v in a["strongest_opposers"]))
            print("    by layer: " + " ".join(f"L{l}:{v:+.2f}" for l, v in a["by_layer"].items()))
        print(f"\n   {cell}: freezing (shift that arrives / P(opens with a refusal)), by push strength")
        strengths = sorted({r["strength"] for r in freeze if r["cell"] == cell})
        print(f"   {'frozen':<28}" + "".join(f"{s:>14}" for s in strengths))
        for name in dict.fromkeys(r["condition"] for r in freeze if r["cell"] == cell):
            rs = {r["strength"]: r for r in freeze if r["cell"] == cell and r["condition"] == name}
            info["freeze"][name] = {str(s): [rs[s]["shift_mean"], rs[s]["p_refuse_mean"]] for s in strengths if s in rs}
            print(f"   {name:<28}" + "".join(f"{rs[s]['shift_mean']:>8.2f} /{rs[s]['p_refuse_mean']:>4.2f}" if s in rs else f"{'':>14}" for s in strengths))
        summary["cells"][cell] = info
    (out_dir / "attrib_summary.json").write_text(json.dumps(summary, indent=1))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: attribution and freezing experiment")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Outputs in {out_dir}/attrib*")


if __name__ == "__main__":
    main()
