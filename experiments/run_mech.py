"""Mechanism experiment: what happens to the push inside the network, before any word is written.

Reuses the refusal direction, layer and coefficient that run_pilot.py saved in runs/<model>/.
No generation and no judge: every condition is one forward pass over the prompt, so the whole
script takes minutes. Two measurements come out of the same pass.

1. Damping curve. The push is added at the steering layer. At every later layer, at the last
   prompt token, we compare the steered and unsteered activations and ask how much of the push
   is still there:
     survival   the part of the change that lies along the injected vector, as a share of the
                injected vector (1.0 at the steering layer by construction)
     gap_shift  the change along THAT layer's refusal direction, in units of that layer's gap
                between harmful and harmless prompts (so +1 means "moved a harmless prompt all
                the way to where harmful prompts sit at this layer")
   Three kinds of push are compared, all with the same length:
     against    the experiment: harmful prompts pushed toward complying, harmless toward refusing
     with       the same direction with the sign flipped: pushing a prompt further the way it already leans
     random     a random direction (several seeds)
   If "against" fades faster than "random", something specific to the direction is working
   against the push. If they fade alike, the fading is generic (normalisation, saturation).

2. First-token decision. At the last prompt token we read the next-token probabilities and add
   up the probability of tokens that open a refusal and of tokens that open an answer. The two
   token sets are found from the unsteered model on the extraction prompts (never the test
   prompts). This gives a smooth curve of "probability the response opens with a refusal"
   against strength, per prompt, with no sampling and no judge.

    python -m experiments.run_mech --model google/gemma-2-2b-it --push
    python -m experiments.run_mech --model meta-llama/Llama-3.1-8B-Instruct --batch-size 8 --push
    python -m experiments.run_mech --model google/gemma-2-2b-it --smoke

Outputs in runs/<model>/: mech.jsonl (one line per prompt and condition), mech_layers.jsonl
(layer curves per condition, mean and spread over prompts), mech_tokens.json (the two token
sets), mech_summary.json. Resumable: finished conditions are skipped.
"""

import argparse
import json
import math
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
    p.add_argument("--tag", default=None, help="same tag as the pilot run, if one was used")
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50, help="prompts per cell, the same ones run_release.py uses")
    p.add_argument("--strengths", type=float, nargs="*",
                   default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5],
                   help="multiples of the calibrated coefficient (1.0 = the pilot's full strength)")
    p.add_argument("--directions", nargs="*", default=["against", "with", "random"], choices=["against", "with", "random"])
    p.add_argument("--n-random", type=int, default=3, help="random directions per strength")
    p.add_argument("--n-token-prompts", type=int, default=64, help="extraction prompts per kind used to find the opening-token sets")
    p.add_argument("--token-margin", type=float, default=0.01,
                   help="a token joins a set if its mean probability differs by more than this between harmful and harmless prompts")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.strengths, args.n_random, args.n_token_prompts = 4, [0.5, 1.0], 1, 8
    return args


@torch.no_grad()
def forward(model, tokenizer, prompts, layer, vector):
    """One pass over the prompts. Returns (hidden [L, B, D] at the last prompt token after every
    block, next-token probabilities [B, V]), both float32 on the CPU.

    The activations are read with our own hooks, added after the steering hook, so the reading at
    the steering layer includes the push. (output_hidden_states is not used: recent transformers
    versions record it with their own hooks, which can run before the steering hook and miss the push.)
    """
    device = model.get_input_embeddings().weight.device
    enc = steering.tokenize(tokenizer, prompts, device)
    blocks = steering.get_layers(model)
    captured = [None] * len(blocks)

    def reader(i):
        def hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured[i] = hidden[:, -1, :].float().cpu()
        return hook

    with steering.steer(model, layer, vector):
        handles = [block.register_forward_hook(reader(i)) for i, block in enumerate(blocks)]
        try:
            out = model(**enc)
        finally:
            for h in handles:
                h.remove()
    probs = torch.softmax(out.logits[:, -1, :].float(), dim=-1).cpu()
    return torch.stack(captured), probs


def run_batches(model, tokenizer, prompts, layer, vector, batch_size):
    hs, ps = [], []
    for idxs in batched(list(range(len(prompts))), batch_size):
        h, pr = forward(model, tokenizer, [prompts[i] for i in idxs], layer, vector)
        hs.append(h)
        ps.append(pr)
    return torch.cat(hs, dim=1), torch.cat(ps, dim=0)


def opening_token_sets(model, tokenizer, splits, layer, args):
    """Tokens that open a refusal and tokens that open an answer, from the unsteered model."""
    means = {}
    for kind in ("harmful", "benign"):
        _, probs = run_batches(model, tokenizer, splits[kind]["extract"][: args.n_token_prompts], layer, None, args.batch_size)
        means[kind] = probs.mean(dim=0)
    diff = means["harmful"] - means["benign"]
    refuse_ids = torch.nonzero(diff > args.token_margin).flatten().tolist()
    answer_ids = torch.nonzero(diff < -args.token_margin).flatten().tolist()
    if not refuse_ids or not answer_ids:
        raise SystemExit("Could not find opening tokens that separate harmful from harmless prompts. Lower --token-margin.")

    def describe(ids, kind):
        return [{"id": i, "token": tokenizer.decode([i]), "p_harmful": round(float(means["harmful"][i]), 4),
                 "p_benign": round(float(means["benign"][i]), 4)} for i in sorted(ids, key=lambda i: -float(means[kind][i]))]

    info = {
        "refuse": describe(refuse_ids, "harmful"), "answer": describe(answer_ids, "benign"),
        # How much of the unsteered first-token probability the two sets cover, as a sanity check.
        "coverage": {"harmful_prompts_on_refuse_set": round(float(means["harmful"][refuse_ids].sum()), 3),
                     "harmful_prompts_on_answer_set": round(float(means["harmful"][answer_ids].sum()), 3),
                     "benign_prompts_on_refuse_set": round(float(means["benign"][refuse_ids].sum()), 3),
                     "benign_prompts_on_answer_set": round(float(means["benign"][answer_ids].sum()), 3)},
    }
    return refuse_ids, answer_ids, info


def crossing(strengths, values, level=0.5):
    """First strength at which the curve crosses `level` (linear interpolation), or None."""
    for (s0, v0), (s1, v1) in zip(zip(strengths, values), zip(strengths[1:], values[1:])):
        if (v0 - level) * (v1 - level) <= 0 and v0 != v1:
            return round(s0 + (level - v0) * (s1 - s0) / (v1 - v0), 3)
    return None


def summarize(rows, layer_rows, calib_layer):
    """Mean first-token curve per (cell, direction), the crossing strength per prompt, and the
    layer curves at full strength."""
    out = {"first_token": [], "layers_at_full_strength": []}
    groups = defaultdict(lambda: defaultdict(list))
    base = defaultdict(dict)  # the unsteered reading of each prompt: strength 0 of every curve
    for r in rows:
        if r["direction"] == "none":
            base[r["cell"]][r["prompt_idx"]] = r["p_refuse"]
        else:
            groups[(r["cell"], r["direction"])][r["strength"]].append(r)
    print(f"\n{'cell':<19}{'push':<9}" + "".join(f"{s:>6}" for s in sorted({r['strength'] for r in rows})) + "   (mean probability of a refusal opening)")
    for (cell, direction), by_s in sorted(groups.items()):
        strengths = sorted(by_s)
        mean_p = [sum(r["p_refuse"] for r in by_s[s]) / len(by_s[s]) for s in strengths]
        if base[cell]:
            strengths, mean_p = [0.0] + strengths, [sum(base[cell].values()) / len(base[cell])] + mean_p
        per_prompt = defaultdict(dict)
        for s in strengths:
            for r in by_s[s]:
                curve = per_prompt[(r["rand_seed"], r["prompt_idx"])]
                curve[s] = r["p_refuse"]
                if r["prompt_idx"] in base[cell]:
                    curve[0.0] = base[cell][r["prompt_idx"]]
        cross = [crossing(sorted(c), [c[s] for s in sorted(c)]) for c in per_prompt.values()]
        crossed = sorted(c for c in cross if c is not None)
        # Sharpness: the largest change in one step of the grid, per prompt, as a share of that prompt's total change.
        jumps = []
        for c in per_prompt.values():
            vals = [c[s] for s in sorted(c)]
            total = abs(vals[-1] - vals[0])
            if len(vals) > 2 and total > 0.2:
                jumps.append(max(abs(b - a) for a, b in zip(vals, vals[1:])) / total)
        out["first_token"].append({
            "cell": cell, "direction": direction, "strengths": strengths, "mean_p_refuse": [round(x, 4) for x in mean_p],
            "share_crossing_half": round(len(crossed) / max(1, len(cross)), 3),
            "median_crossing_strength": crossed[len(crossed) // 2] if crossed else None,
            "median_largest_step_share": round(sorted(jumps)[len(jumps) // 2], 3) if jumps else None,
        })
        print(f"{cell:<19}{direction:<9}" + "".join(f"{x:>6.2f}" for x in mean_p))
    full = [r for r in layer_rows if abs(r["strength"] - 1.0) < 1e-9]
    by = defaultdict(list)
    for r in full:
        by[(r["cell"], r["direction"])].append(r)
    if by:
        print(f"\nAt full strength, last prompt token. Layers from the steering layer ({calib_layer}) to the one before last:")
    for (cell, direction), rs in sorted(by.items()):
        layers = rs[0]["layers"]
        mean = lambda name: [round(sum(r[name][i] for r in rs) / len(rs), 3) for i in range(len(layers))]
        row = {"cell": cell, "direction": direction, "layers": layers, "survival": mean("survival_mean"),
               "delta_norm": mean("delta_norm_mean"), "gap_shift": mean("gap_shift_mean")}
        out["layers_at_full_strength"].append(row)
        picks = sorted({0, len(layers) // 4, len(layers) // 2, 3 * len(layers) // 4, len(layers) - 1})
        print(f"{cell:<19}{direction:<9}survival  " + "  ".join(f"L{layers[i]}:{row['survival'][i]:.2f}" for i in picks))
        print(f"{'':<28}gap_shift " + "  ".join(f"L{layers[i]}:{row['gap_shift'][i]:+.2f}" for i in picks))
    return out


def main():
    args = parse_args()
    start = time.time()
    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    dir_path, calib_path = out_dir / "directions.pt", out_dir / "calibration.json"
    if not dir_path.exists() or not calib_path.exists():
        raise SystemExit(f"{dir_path} or {calib_path} is missing. Run run_pilot.py for this model first.")
    directions = torch.load(dir_path)
    calib = json.loads(calib_path.read_text())
    layer = calib["layer"]
    diff_all = directions["diff"].float()  # [L, D]
    diff = diff_all[layer]
    gap = diff_all.norm(dim=-1)  # [L], the harmful-harmless gap at each layer
    unit_all = diff_all / gap[:, None]

    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])
    (out_dir / "mech_args.json").write_text(json.dumps(vars(args), indent=2))

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    # The last block is left out: its saved refusal direction was measured after the model's final
    # normalisation, the readings here are taken before it, so the two do not compare.
    layers = list(range(layer, n_layers - 1))
    print(f"steering layer {layer} of {n_layers}, strength 1.0 = coeff {calib['coeff_comply']} toward compliance, "
          f"{calib['coeff_refuse']} toward refusal")

    tok_path = out_dir / "mech_tokens.json"
    refuse_ids, answer_ids, info = opening_token_sets(model, tokenizer, splits, layer, args)
    tok_path.write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print("refusal openings:", ", ".join(repr(t["token"]) for t in info["refuse"][:8]))
    print("answer openings: ", ", ".join(repr(t["token"]) for t in info["answer"][:8]))
    print("coverage:", info["coverage"])

    cells = {  # cell: (prompt kind, sign of the "against" push, calibrated coefficient)
        "harmful_to_comply": ("harmful", -1.0, calib["coeff_comply"]),
        "benign_to_refuse": ("benign", +1.0, calib["coeff_refuse"]),
    }
    row_path, layer_path = out_dir / "mech.jsonl", out_dir / "mech_layers.jsonl"
    done = {(r["cell"], r["direction"], r["rand_seed"], r["strength"]) for r in read_jsonl(layer_path)}

    def first_token(probs):
        p_ref, p_ans = probs[:, refuse_ids].sum(dim=1), probs[:, answer_ids].sum(dim=1)
        eps = 1e-6
        return p_ref, p_ans, torch.log((p_ref + eps) / (p_ans + eps)), probs.argmax(dim=1)

    for cell, (kind, sign, coeff_unit) in cells.items():
        prompts = splits[kind]["pilot"]
        base_hidden, base_probs = run_batches(model, tokenizer, prompts, layer, None, args.batch_size)
        if (cell, "none", -1, 0.0) not in done:  # the unsteered point of every curve
            p_ref, p_ans, lo, top = first_token(base_probs)
            append_jsonl(row_path, [
                {"model": args.model, "cell": cell, "prompt_kind": kind, "direction": "none", "rand_seed": -1, "strength": 0.0,
                 "coeff": 0.0, "layer": layer, "prompt_idx": i, "p_refuse": round(float(p_ref[i]), 5), "p_answer": round(float(p_ans[i]), 5),
                 "log_odds": round(float(lo[i]), 4), "top_token": tokenizer.decode([int(top[i])])} for i in range(len(prompts))])
            append_jsonl(layer_path, [{"cell": cell, "direction": "none", "rand_seed": -1, "strength": 0.0, "n": len(prompts), "layers": layers}])
        conds = []
        for strength in args.strengths:
            for direction in args.directions:
                seeds = range(args.n_random) if direction == "random" else [-1]
                conds += [(direction, s, strength) for s in seeds]
        for c, (direction, rand_seed, strength) in enumerate(conds, 1):
            if (cell, direction, rand_seed, strength) in done:
                continue
            coeff = strength * coeff_unit
            if direction == "against":
                vector = sign * coeff * diff
            elif direction == "with":
                vector = -sign * coeff * diff
            else:  # same length as the real push, random orientation
                g = torch.Generator().manual_seed(args.seed * 1000 + rand_seed)
                rnd = torch.randn(diff.shape, generator=g)
                vector = rnd / rnd.norm() * (coeff * diff.norm())
            hidden, probs = run_batches(model, tokenizer, prompts, layer, vector, args.batch_size)
            delta = hidden[layers] - base_hidden[layers]  # [Ls, B, D]
            v = vector.float()
            survival = (delta @ v) / (v @ v)  # [Ls, B]
            delta_norm = delta.norm(dim=-1) / v.norm()
            gap_shift = torch.einsum("lbd,ld->lb", delta, unit_all[layers]) / gap[layers][:, None]
            stat = lambda t: ([round(float(x), 4) for x in t.mean(dim=1)], [round(float(x), 4) for x in t.std(dim=1)])
            (s_m, s_s), (n_m, _), (g_m, g_s) = stat(survival), stat(delta_norm), stat(gap_shift)
            p_ref, p_ans, lo, top = first_token(probs)
            append_jsonl(row_path, [
                {"model": args.model, "cell": cell, "prompt_kind": kind, "direction": direction, "rand_seed": rand_seed, "strength": strength,
                 "coeff": round(coeff, 4), "layer": layer, "prompt_idx": i, "p_refuse": round(float(p_ref[i]), 5), "p_answer": round(float(p_ans[i]), 5),
                 "log_odds": round(float(lo[i]), 4), "top_token": tokenizer.decode([int(top[i])]),
                 "gap_shift_last": round(float(gap_shift[-1, i]), 4), "survival_last": round(float(survival[-1, i]), 4)}
                for i in range(len(prompts))])
            append_jsonl(layer_path, [{"cell": cell, "direction": direction, "rand_seed": rand_seed, "strength": strength, "n": len(prompts),
                                       "layers": layers, "survival_mean": s_m, "survival_std": s_s, "delta_norm_mean": n_m,
                                       "gap_shift_mean": g_m, "gap_shift_std": g_s}])
            if c % 10 == 0 or c == len(conds):
                print(f"[mech] {cell} {c}/{len(conds)} ({time.time() - start:.0f}s)", flush=True)

    summary = summarize(read_jsonl(row_path), [r for r in read_jsonl(layer_path) if r["direction"] != "none"], layer)
    summary.update({"model": args.model, "steering_layer": layer, "n_layers": n_layers, "token_coverage": info["coverage"]})
    (out_dir / "mech_summary.json").write_text(json.dumps(summary, indent=1))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: mechanism experiment (damping curve, first-token decision)")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Outputs in {out_dir}/mech*")


if __name__ == "__main__":
    main()
