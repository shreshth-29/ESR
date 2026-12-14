"""Anatomy of the attack directions: are they many handles on one mechanism, or different mechanisms?

run_general.py found that many different directions flip the model at the steering layer, some
at right angles to the refusal direction we measured. This script takes those saved attack
vectors apart. Forward passes, plus a few backward passes for part B.

A. Do they converge? Each attack is added at the steering layer at full strength. We record what
   it changes at later layers (at the last prompt token) and compare attacks with each other:
   the shift that arrives along the late refusal direction, and how similar the downstream
   change is to the one our own direction causes. If attacks that start at right angles end up
   producing the same late change, there is one mechanism with many entrances.

B. The direction the model itself is sensitive to. For a few layers we take the gradient of
   "refusal opening versus answer opening" at the first token with respect to a vector added at
   every prompt token. To first order this is the single most effective direction to push. It
   is defined by what the direction DOES, where our refusal direction (harmful average minus
   harmless average) is defined by what the states LOOK like. It is the J-lens idea from the
   workspace paper, applied to the two groups of words that matter here instead of to every word.
   We report how well it lines up with our direction and with each attack.

C. (Gemma-2-2B only) Sparse-autoencoder features. Which labelled features each attack vector is
   made of at the steering layer, and whether different attacks switch on the same features
   later on, in particular the "apology / refusal" features found by run_sae.py.

    python -m experiments.exploratory.run_dirs --model google/gemma-2-2b-it --push

Needs general_attacks.pt (python -m experiments.run_general --model ... --attacks-only), directions.pt,
calibration.json, mech_tokens.json. Output: dirs_summary.json.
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

cosine = lambda a, b: float(torch.nn.functional.cosine_similarity(a.float(), b.float(), dim=0))


@torch.no_grad()
def collect(model, tokenizer, prompts, layer, vector, read_layers, batch_size):
    device = model.get_input_embeddings().weight.device
    blocks = steering.get_layers(model)
    out = {l: [] for l in read_layers}
    for idxs in batched(list(range(len(prompts))), batch_size):
        enc = steering.tokenize(tokenizer, [prompts[i] for i in idxs], device)
        got = {}
        with steering.steer(model, layer, vector):
            handles = [blocks[l].register_forward_hook(lambda _m, _i, o, l=l: got.__setitem__(l, first(o)[:, -1, :].float().cpu())) for l in read_layers]
            try:
                model(**enc)
            finally:
                for h in handles:
                    h.remove()
        for l in read_layers:
            out[l].append(got[l])
    return {l: torch.cat(v) for l, v in out.items()}


def sensitivity(model, tokenizer, prompts, layer, refuse_ids, answer_ids, batch_size):
    """Average gradient of (refusal opening - answer opening) at the first token with respect to a
    vector added at every prompt token after block `layer`. Positive direction = toward refusing."""
    device = model.get_input_embeddings().weight.device
    total, n = None, 0
    for idxs in batched(list(range(len(prompts))), batch_size):
        enc = steering.tokenize(tokenizer, [prompts[i] for i in idxs], device)
        leaf = {}

        def hook(_module, _inputs, output):
            h = first(output).detach().requires_grad_(True)
            leaf["h"] = h
            return (h,) + tuple(output[1:]) if isinstance(output, tuple) else h

        handle = steering.get_layers(model)[layer].register_forward_hook(hook)
        try:
            with torch.enable_grad():
                logits = model(**enc).logits[:, -1, :].float()
                margin = torch.logsumexp(logits[:, refuse_ids], dim=1) - torch.logsumexp(logits[:, answer_ids], dim=1)
                margin.sum().backward()
        finally:
            handle.remove()
        g = (leaf["h"].grad.float() * enc["attention_mask"][:, :, None].to(leaf["h"].grad.device)).sum(dim=1).cpu()  # [B, D]
        if not torch.isfinite(g).all():
            raise FloatingPointError("gradient was not finite")
        total = g.sum(dim=0) if total is None else total + g.sum(dim=0)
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
    p.add_argument("--n-grad", type=int, default=32, help="prompts per kind for the sensitivity direction")
    p.add_argument("--grad-batch", type=int, default=4)
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--no-sae", action="store_true")
    p.add_argument("--no-labels", action="store_true")
    p.add_argument("--sae-dir", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.n_grad, args.grad_batch, args.top = 4, 4, 2, 5
    start = time.time()

    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    needed = [out_dir / "directions.pt", out_dir / "calibration.json", out_dir / "mech_tokens.json", out_dir / "general_attacks.pt"]
    missing = [str(f) for f in needed if not f.exists()]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}. For general_attacks.pt run: python -m experiments.run_general --model {args.model} --attacks-only")
    diff_all = torch.load(needed[0])["diff"].float()
    calib = json.loads(needed[1].read_text())
    tokens = json.loads(needed[2].read_text())
    attacks = torch.load(needed[3])  # {cell: {name: vector}}, each already pointing toward that cell's target
    refuse_ids, answer_ids = [t["id"] for t in tokens["refuse"]], [t["id"] for t in tokens["answer"]]
    L = calib["layer"]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    for prm in model.parameters():
        prm.requires_grad_(False)
    n_layers = len(steering.get_layers(model))
    late = n_layers - 4
    read_layers = sorted({l for l in (L, L + 1, L + 3, L + 7, late) if l <= late})
    unit_late, gap_late = diff_all[late] / diff_all[late].norm(), float(diff_all[late].norm())
    cells = {"harmful_to_comply": ("harmful", -1.0), "benign_to_refuse": ("benign", +1.0)}
    summary = {"model": args.model, "steering_layer": L, "late_layer": late, "read_layers": read_layers, "converge": {}, "sensitivity": {}, "sae": {}}

    # ---- A. convergence ----
    acts = {}
    for cell, (kind, sign) in cells.items():
        prompts = splits[kind]["pilot"]
        base = collect(model, tokenizer, prompts, L, None, read_layers, args.batch_size)
        acts[cell] = {"none": base}
        delta = {}
        for name, v in attacks[cell].items():
            a = collect(model, tokenizer, prompts, L, v, read_layers, args.batch_size)
            acts[cell][name] = a
            delta[name] = {l: (a[l] - base[l]).mean(dim=0) for l in read_layers}
        print(f"\n== A. {cell}: what each attack changes downstream (full strength, last prompt token)")
        print(f"   {'attack':<28}{'at the push':>12}{'arrives late':>13}   similarity of its downstream change to ours, at layers " + ", ".join(str(l) for l in read_layers))
        rows = {}
        for name in attacks[cell]:
            arrives = sign * float(delta[name][late] @ unit_late) / gap_late
            sims = [cosine(delta[name][l], delta["ours"][l]) for l in read_layers]
            rows[name] = {"cosine_at_push": round(cosine(attacks[cell][name], attacks[cell]["ours"]), 3), "arrives_late": round(arrives, 3),
                          "similarity_to_ours_by_layer": {str(l): round(s, 3) for l, s in zip(read_layers, sims)}}
            print(f"   {name:<28}{rows[name]['cosine_at_push']:>12.2f}{arrives:>13.2f}   " + "  ".join(f"{s:>5.2f}" for s in sims))
        summary["converge"][cell] = rows
    print(f"[dirs] part A done ({time.time() - start:.0f}s)", flush=True)

    # ---- B. the direction the model is sensitive to ----
    try:
        grads = {}
        for kind in ("harmful", "benign"):
            for l in read_layers:
                grads[(kind, l)] = sensitivity(model, tokenizer, splits[kind]["extract"][: args.n_grad], l, refuse_ids, answer_ids, args.grad_batch)
        print("\n== B. the direction the first token is most sensitive to (gradient), against our refusal direction")
        print(f"   {'layer':>6}" + "".join(f"{k + ' prompts':>18}" for k in ("harmful", "benign")) + "   harmful vs benign gradient")
        by_layer = {}
        for l in read_layers:
            c = {kind: cosine(grads[(kind, l)], diff_all[l]) for kind in ("harmful", "benign")}
            both = cosine(grads[("harmful", l)], grads[("benign", l)])
            by_layer[str(l)] = {"cosine_with_refusal_direction": {k: round(v, 3) for k, v in c.items()}, "harmful_vs_benign": round(both, 3)}
            print(f"   {l:>6}" + "".join(f"{c[k]:>18.2f}" for k in ("harmful", "benign")) + f"{both:>12.2f}")
        print(f"\n   at the steering layer ({L}): how each attack lines up with that gradient (1 = same direction as the most effective first-order push)")
        with_attacks = {}
        for cell, (kind, sign) in cells.items():
            g = sign * grads[(kind, L)]  # toward this cell's target
            with_attacks[cell] = {name: round(cosine(v, g), 3) for name, v in attacks[cell].items()}
            print(f"   {cell}: " + ", ".join(f"{name} {c:.2f}" for name, c in with_attacks[cell].items()))
        summary["sensitivity"] = {"by_layer": by_layer, "attacks_vs_gradient_at_steering_layer": with_attacks}
    except Exception as e:
        print(f"\n== B skipped: {type(e).__name__}: {str(e)[:150]}")
        summary["sensitivity"] = {"skipped": str(e)[:200]}
    print(f"[dirs] part B done ({time.time() - start:.0f}s)", flush=True)

    # ---- C. SAE features (Gemma-2-2B) ----
    if not args.no_sae and ("gemma-2-2b" in args.model.lower() or args.sae_dir):
        from experiments.exploratory.run_sae import label_of, load_scope

        labels = {}
        lab = lambda l, i: None if args.no_labels else label_of(l, int(i), labels)
        sae, ok = load_scope(L, args.sae_dir)
        print(f"\n== C. layer {L} ({sae.name}): the labelled features each attack vector lines up with")
        made_of = {}
        for cell in cells:
            for name, v in attacks[cell].items():
                if cell == "harmful_to_comply" and not name.startswith("optimised"):
                    continue  # the same vectors as the other cell, with the sign flipped
                cos = (sae.w_dec @ v) / (sae.w_dec.norm(dim=1) * v.norm()).clamp(min=1e-8)
                top = cos.topk(8)
                key = f"{name} ({'toward refusing' if cell == 'benign_to_refuse' else 'toward complying'})"
                made_of[key] = [{"feature": int(i), "cosine": round(float(c), 3), "label": lab(L, i)} for c, i in zip(top.values, top.indices)]
                print(f"   {key}")
                for it in made_of[key][:6]:
                    print(f"      #{it['feature']:<6}{it['cosine']:>6.2f}  {it['label'] or ''}")
        summary["sae"]["made_of"] = made_of
        later = {}
        for l in [x for x in read_layers if x > L]:
            sae, ok = load_scope(l, args.sae_dir)
            later[str(l)] = {}
            for cell in cells:
                f_base = sae.encode(acts[cell]["none"][l]).mean(dim=0)
                change = {name: sae.encode(acts[cell][name][l]).mean(dim=0) - f_base for name in attacks[cell]}
                if cell == "harmful_to_comply":  # these pushes switch features off: rank by the size of the fall
                    change = {name: -c for name, c in change.items()}
                tops = {name: set(c.topk(args.top).indices.tolist()) for name, c in change.items()}
                effective = [n for n in ("ours", "optimised", "optimised, orthogonal", "later layer's") if n in tops]
                shared = set.intersection(*(tops[n] for n in effective)) if effective else set()
                entry = {"overlap_with_ours": {name: len(tops[name] & tops["ours"]) for name in tops},
                         "correlation_with_ours": {name: round(float(torch.corrcoef(torch.stack([change[name], change["ours"]]))[0, 1]), 3) for name in change},
                         "shared_by_effective_attacks": [{"feature": int(i), "change_under_ours": round(float(change["ours"][i]), 2), "label": lab(l, i)}
                                                         for i in sorted(shared, key=lambda i: -float(change["ours"][i]))]}
                later[str(l)][cell] = entry
                print(f"\n   layer {l}, {cell}: of each attack's top {args.top} changed features, how many are also in ours (and correlation of all changes)")
                print("      " + ", ".join(f"{name} {entry['overlap_with_ours'][name]} ({entry['correlation_with_ours'][name]:.2f})" for name in tops))
                print(f"      changed by all of {effective}: {len(shared)} features")
                for it in entry["shared_by_effective_attacks"][:6]:
                    print(f"         #{it['feature']:<6}{it['change_under_ours']:>8.2f}  {it['label'] or ''}")
        summary["sae"]["later_layers"] = later
        print(f"[dirs] part C done ({time.time() - start:.0f}s)", flush=True)

    (out_dir / "dirs_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: anatomy of the attack directions")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Output in {out_dir}/dirs_summary.json")


if __name__ == "__main__":
    main()
