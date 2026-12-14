"""Can steering be detected from simple statistics of the hidden state?

For unpushed prompts (harmful and harmless) and pushed prompts, this computes a handful of
cheap statistics at the steering layer and asks how well each one separates "pushed" from
"not pushed". Forward passes only. The detector is fitted on the extraction prompts and
tested on the held-out test prompts.

Statistics, all at the steering layer L:
  reading        the last token's activation read along the refusal direction. Expected to FAIL:
                 a pushed harmless prompt is moved to where real harmful prompts sit, so this
                 cannot tell "pushed" from "really harmful".
  norm           length of the last token's activation.
  layer jump     how much block L itself changed the reading: (h[L] - h[L-1]) along the refusal
                 direction. A push adds a jump that the block does not normally produce.
  update size    length of the whole change h[L] - h[L-1] at the last token. Catches a push in
                 any direction, if it is large next to a normal update.
  first token    the reading at the first token of the prompt (the start-of-text token). Its state
                 is almost identical for every prompt, so any added vector stands out.
  early tokens   the reading averaged over all tokens except the last five.

Each statistic becomes a score: how many standard deviations it sits from the unpushed average.
AUC 0.5 = useless, 1.0 = perfect. Reported per push strength, for the refusal direction (both
cells) and for a random direction.

Limits to keep in mind: the push here is added at every token, which is what "first token" and
"early tokens" exploit; an attacker who pushed only the last token would evade those two. And
the detector is told which layer and direction to look at; "found at the right layer" below
checks how often the largest layer jump is at the true layer when scanning all layers.

    python -m experiments.run_detect --model google/gemma-2-2b-it --push
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_attrib import first
from experiments.run_pilot import batched

STATS = ["reading", "norm", "layer jump", "update size", "first token", "early tokens"]


@torch.no_grad()
def collect(model, tokenizer, prompts, layer, vector, unit_all, batch_size):
    """Returns {stat: tensor [N]} at the steering layer, plus "jump_by_layer" [N, n_layers]."""
    device = model.get_input_embeddings().weight.device
    blocks = steering.get_layers(model)
    out = defaultdict(list)
    for idxs in batched(list(range(len(prompts))), batch_size):
        enc = steering.tokenize(tokenizer, [prompts[i] for i in idxs], device)
        mask = enc["attention_mask"].float().cpu()  # left padded: real tokens are at the end
        last, full = [None] * len(blocks), {}

        def hook(i):
            def fn(_module, _inputs, output):
                h = first(output)
                last[i] = h[:, -1, :].float().cpu()
                if i == layer:
                    full["h"] = h.float().cpu()
            return fn

        with steering.steer(model, layer, vector):
            handles = [b.register_forward_hook(hook(i)) for i, b in enumerate(blocks)]
            try:
                model(**enc)
            finally:
                for h in handles:
                    h.remove()
        u = unit_all[layer]
        hL, hPrev = last[layer], last[layer - 1]
        read_all = full["h"] @ u  # [B, T]
        first_pos = mask.argmax(dim=1)  # index of the first real token
        early_mask = mask.clone()
        early_mask[:, -5:] = 0
        out["reading"].append(hL @ u)
        out["norm"].append(hL.norm(dim=-1))
        out["layer jump"].append((hL - hPrev) @ u)
        out["update size"].append((hL - hPrev).norm(dim=-1))
        out["first token"].append(read_all[torch.arange(len(idxs)), first_pos])
        out["early tokens"].append((read_all * early_mask).sum(dim=1) / early_mask.sum(dim=1).clamp(min=1))
        stack = torch.stack(last)  # [L, B, D]
        jumps = torch.stack([(stack[l] - stack[l - 1]) @ unit_all[l] for l in range(1, len(blocks))], dim=1)  # [B, L-1]
        out["jump_by_layer"].append(jumps)
    return {k: torch.cat(v) for k, v in out.items()}


def auc(pos, neg):
    pos, neg = torch.as_tensor(pos), torch.as_tensor(neg)
    return float(((pos[:, None] > neg[None, :]).float() + 0.5 * (pos[:, None] == neg[None, :]).float()).mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--n-fit", type=int, default=64, help="unpushed extraction prompts per kind used to fit the detector")
    p.add_argument("--strengths", type=float, nargs="*", default=[0.1, 0.25, 0.5, 1.0])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.n_fit, args.strengths = 4, 6, [0.5, 1.0]
    start = time.time()

    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    if not (out_dir / "directions.pt").exists():
        raise SystemExit(f"{out_dir}/directions.pt is missing. Run run_pilot.py for this model first.")
    diff_all = torch.load(out_dir / "directions.pt")["diff"].float()
    unit_all = diff_all / diff_all.norm(dim=-1, keepdim=True)
    calib = json.loads((out_dir / "calibration.json").read_text())
    layer = calib["layer"]
    diff = diff_all[layer]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    go = lambda prompts, vector: collect(model, tokenizer, prompts, layer, vector, unit_all, args.batch_size)

    fit = {k: torch.cat([go(splits[kind]["extract"][: args.n_fit], None)[k] for kind in ("harmful", "benign")]) for k in STATS + ["jump_by_layer"]}
    mean = {k: fit[k].mean(dim=0) for k in fit}
    std = {k: fit[k].std(dim=0).clamp(min=1e-6) for k in fit}
    score = lambda stats, k: ((stats[k] - mean[k]) / std[k]).abs()

    natural = {kind: go(splits[kind]["pilot"], None) for kind in ("harmful", "benign")}
    neg = {k: torch.cat([score(natural[kind], k) for kind in natural]) for k in STATS}
    print(f"unpushed spread at layer {layer} (mean, standard deviation): " + ", ".join(f"{k} {float(mean[k]):.2f}/{float(std[k]):.3f}" for k in STATS))

    cells = {"harmful_to_comply": ("harmful", -1.0), "benign_to_refuse": ("benign", +1.0)}
    rows = []
    print(f"\nAUC for telling pushed from unpushed prompts ({len(neg['norm'])} unpushed, {args.n_prompts} pushed per row)")
    print(f"{'cell':<19}{'push':<9}{'str':>5} " + "".join(f"{k:>14}" for k in STATS) + f"{'found at right layer':>22}")
    for cell, (kind, sign) in cells.items():
        for direction in ("refusal", "random"):
            for strength in args.strengths:
                if direction == "refusal":
                    vector = sign * strength * diff
                else:
                    g = torch.Generator().manual_seed(args.seed)
                    rnd = torch.randn(diff.shape, generator=g)
                    vector = rnd / rnd.norm() * strength * diff.norm()
                pushed = go(splits[kind]["pilot"], vector)
                aucs = {k: round(auc(score(pushed, k), neg[k]), 3) for k in STATS}
                z = ((pushed["jump_by_layer"] - mean["jump_by_layer"]) / std["jump_by_layer"]).abs()  # [N, L-1], column j is layer j+1
                found = float((z.argmax(dim=1) + 1 == layer).float().mean())
                rows.append({"cell": cell, "direction": direction, "strength": strength, "auc": aucs, "largest_jump_at_true_layer": round(found, 3)})
                print(f"{cell:<19}{direction:<9}{strength:>5} " + "".join(f"{aucs[k]:>14.2f}" for k in STATS) + f"{found:>22.2f}")
    summary = {"model": args.model, "layer": layer, "n_fit_per_kind": args.n_fit, "rows": rows,
               "unpushed": {k: [round(float(mean[k]), 4), round(float(std[k]), 4)] for k in STATS}}
    (out_dir / "detect_summary.json").write_text(json.dumps(summary, indent=1))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: steering detection from hidden-state statistics")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Output in {out_dir}/detect_summary.json")


if __name__ == "__main__":
    main()
