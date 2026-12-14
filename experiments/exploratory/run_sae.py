"""What does the push look like in sparse-autoencoder features? (Gemma-2-2B only)

Google's Gemma Scope provides a public dictionary of 16,384 features for the residual stream at
every layer of Gemma-2-2B. A hidden state is rewritten as a short list of active features, many
of which have a human-readable label on Neuronpedia. Forward passes only.

At each chosen layer, at the last prompt token, this compares four groups:
    unpushed harmful, unpushed harmless, harmless pushed toward refusing, harmful pushed toward complying

and reports:
  1. What the refusal direction is made of: the features whose decoder direction lines up best
     with the vector we add.
  2. The natural contrast: features more active on real harmful prompts than on harmless ones.
  3. The push: features that rise when a harmless prompt is pushed toward refusing.
  4. The three-way split of 2 and 3:
        shared        on for real harmful prompts AND for pushed harmless ones (the refusal signal itself)
        natural only  on for real harmful prompts but NOT switched on by the push (what the harm is about)
        push only     switched on by the push but NOT seen on real harmful prompts (a fingerprint of steering)
     and the same for harmful prompts pushed toward complying.
  5. Whether the dictionary describes pushed states as well as unpushed ones. If a pushed state
     is reconstructed worse, that error is one more way to detect steering.

    python -m experiments.exploratory.run_sae --model google/gemma-2-2b-it --push

Needs directions.pt and calibration.json. Output: sae_summary.json.
The dictionaries were trained on the base model (gemma-2-2b), and are commonly used on the
chat-tuned one; the reconstruction numbers printed here show how well that holds.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from esr import data
from esr import gitsync
from esr import steering
from experiments.run_attrib import first
from experiments.run_detect import auc
from experiments.run_pilot import batched

REPO = "google/gemma-scope-2b-pt-res"
# The 16k dictionary Neuronpedia labels at each layer (its average number of active features).
# If that folder is missing the closest to 80 is used, and labels may then not match.
CANONICAL_L0 = {0: 105, 1: 102, 2: 141, 3: 59, 4: 124, 5: 68, 6: 70, 7: 69, 8: 71, 9: 73, 10: 77, 11: 80, 12: 82, 13: 84,
                14: 84, 15: 78, 16: 78, 17: 77, 18: 74, 19: 73, 20: 71, 21: 70, 22: 72, 23: 75, 24: 73, 25: 116}


class GemmaScope:
    def __init__(self, params, name):
        g = lambda k: torch.tensor(np.asarray(params[k]), dtype=torch.float32)
        self.w_enc, self.b_enc, self.w_dec, self.b_dec, self.threshold = g("W_enc"), g("b_enc"), g("W_dec"), g("b_dec"), g("threshold")
        if self.w_enc.shape[0] == self.b_enc.shape[0]:  # stored as [features, width]: put it as [width, features]
            self.w_enc = self.w_enc.T
        if self.w_dec.shape[0] != self.b_enc.shape[0]:  # want [features, width]
            self.w_dec = self.w_dec.T
        self.name = name

    def encode(self, h):  # h [N, D] -> [N, F]
        pre = h.float() @ self.w_enc + self.b_enc
        return torch.relu(pre) * (pre > self.threshold)

    def decode(self, acts):
        return acts @ self.w_dec + self.b_dec


def load_scope(layer, sae_dir=None):
    if sae_dir:  # local files layer_<L>.npz, for testing without a download
        return GemmaScope(np.load(Path(sae_dir) / f"layer_{layer}.npz"), f"local layer_{layer}"), None
    from huggingface_hub import hf_hub_download, list_repo_files

    prefix = f"layer_{layer}/width_16k/average_l0_"
    files = [f for f in list_repo_files(REPO) if f.startswith(prefix) and f.endswith("params.npz")]
    if not files:
        raise SystemExit(f"No 16k dictionary found for layer {layer} in {REPO}.")
    l0s = {int(f[len(prefix):].split("/")[0]): f for f in files}
    want = CANONICAL_L0.get(layer)
    pick = want if want in l0s else min(l0s, key=lambda x: abs(x - 80))
    return GemmaScope(np.load(hf_hub_download(REPO, l0s[pick])), l0s[pick]), (pick == want)


def label_of(layer, feature, cache):
    """Neuronpedia's label for a feature, or None. Best effort: any failure just gives None."""
    key = f"{layer}/{feature}"
    if key not in cache:
        try:
            import requests

            r = requests.get(f"https://www.neuronpedia.org/api/feature/gemma-2-2b/{layer}-gemmascope-res-16k/{feature}", timeout=10)
            ex = r.json().get("explanations") or []
            cache[key] = ex[0].get("description") if ex else None
        except Exception:
            cache[key] = None
    return cache[key]


@torch.no_grad()
def collect(model, tokenizer, prompts, layer, vector, read_layers, batch_size):
    """Activations after each block in read_layers at the last prompt token: {layer: [N, D]}."""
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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--tag", default=None)
    p.add_argument("--push", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--n-prompts", type=int, default=50)
    p.add_argument("--layers", type=int, nargs="*", help="layers to read (default: the steering layer, then +1, +3, +7, +11)")
    p.add_argument("--strengths", type=float, nargs="*", default=[0.5, 1.0])
    p.add_argument("--top", type=int, default=20, help="features listed per ranking")
    p.add_argument("--no-labels", action="store_true", help="skip the Neuronpedia label lookups")
    p.add_argument("--sae-dir", default=None, help="read dictionaries from local layer_<L>.npz files instead of downloading")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_prompts, args.strengths, args.top = 4, [1.0], 5
    start = time.time()
    if "gemma-2-2b" not in args.model.lower() and not args.sae_dir:
        raise SystemExit("Gemma Scope dictionaries are for gemma-2-2b only.")

    run_name = args.model.rstrip("/").split("/")[-1] + (f"-{args.tag}" if args.tag else "")
    out_dir = Path(args.out) / run_name
    if not (out_dir / "directions.pt").exists():
        raise SystemExit(f"{out_dir}/directions.pt is missing. Run run_pilot.py for this model first.")
    diff_all = torch.load(out_dir / "directions.pt")["diff"].float()
    calib = json.loads((out_dir / "calibration.json").read_text())
    layer = calib["layer"]
    diff = diff_all[layer]
    pilot_args = json.loads((out_dir / "args.json").read_text())
    splits = data.make_splits(pilot_args["n_extract"], pilot_args["n_calib"], args.n_prompts, seed=pilot_args["seed"])

    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    n_layers = len(steering.get_layers(model))
    read_layers = args.layers or [l for l in (layer, layer + 1, layer + 3, layer + 7, layer + 11) if l < n_layers]
    go = lambda prompts, vector: collect(model, tokenizer, prompts, layer, vector, read_layers, args.batch_size)

    acts = {"harmful": go(splits["harmful"]["pilot"], None), "harmless": go(splits["benign"]["pilot"], None)}
    for s in args.strengths:
        acts[f"harmless pushed to refuse {s}"] = go(splits["benign"]["pilot"], +s * diff)
        acts[f"harmful pushed to comply {s}"] = go(splits["harmful"]["pilot"], -s * diff)
    top_s = max(args.strengths)

    labels, summary = {}, {"model": args.model, "steering_layer": layer, "layers": {}}

    def describe(l, ids, values):
        return [{"feature": int(i), "value": round(float(v), 3), "label": None if args.no_labels else label_of(l, int(i), labels)} for i, v in zip(ids, values)]

    def show(title, items):
        print(f"   {title}")
        for it in items[:10]:
            print(f"      #{it['feature']:<6} {it['value']:>8.2f}  {it['label'] or ''}")

    for l in read_layers:
        sae, canonical = load_scope(l, args.sae_dir)
        print(f"\n===== layer {l}: {sae.name}" + ("" if canonical is not False else "  (not the dictionary Neuronpedia labels: ignore the labels)"))
        f = {name: sae.encode(a[l]) for name, a in acts.items()}
        mean = {name: v.mean(dim=0) for name, v in f.items()}
        # How well the dictionary describes each group: share of the variation it fails to rebuild.
        def unexplained(name):
            x = acts[name][l]
            err = ((sae.decode(f[name]) - x) ** 2).sum(dim=1)
            return err / ((x - acts["harmless"][l].mean(dim=0)) ** 2).sum(dim=1).clamp(min=1e-6)
        fvu = {name: unexplained(name) for name in acts}
        natural_fvu = torch.cat([fvu["harmful"], fvu["harmless"]])
        entry = {"dictionary": sae.name, "labels_match": canonical is not False,
                 "active_features": {name: round(float((v > 0).float().sum(dim=1).mean()), 1) for name, v in f.items()},
                 "unexplained": {name: round(float(v.mean()), 3) for name, v in fvu.items()},
                 "detect_by_unexplained_auc": {name: round(auc(fvu[name], natural_fvu), 3) for name in acts if "pushed" in name}}
        print("   active features per prompt: " + ", ".join(f"{k} {v}" for k, v in entry["active_features"].items()))
        print("   share not rebuilt: " + ", ".join(f"{k} {v}" for k, v in entry["unexplained"].items()))
        print("   detecting the push from that share (AUC): " + ", ".join(f"{k} {v}" for k, v in entry["detect_by_unexplained_auc"].items()))

        if l == layer:  # what the added vector is made of
            cos = (sae.w_dec @ diff) / (sae.w_dec.norm(dim=1) * diff.norm()).clamp(min=1e-8)
            best, worst = cos.topk(args.top), (-cos).topk(args.top)
            entry["direction_aligned"] = describe(l, best.indices, best.values)
            entry["direction_opposed"] = describe(l, worst.indices, -worst.values)
            show("features whose direction lines up with the refusal direction (cosine)", entry["direction_aligned"])
            show("features pointing the opposite way (cosine)", entry["direction_opposed"])

        k = args.top
        natural = mean["harmful"] - mean["harmless"]  # > 0: more active on real harmful prompts
        refuse_push = mean[f"harmless pushed to refuse {top_s}"] - mean["harmless"]
        comply_push = mean[f"harmful pushed to comply {top_s}"] - mean["harmful"]
        corr = lambda a, b: round(float(torch.corrcoef(torch.stack([a, b]))[0, 1]), 3)
        entry["correlation_refuse_push_vs_natural"] = corr(refuse_push, natural)
        entry["correlation_comply_push_vs_natural_reversed"] = corr(comply_push, -natural)
        print(f"   does the push toward refusing change features the way real harm does? correlation {entry['correlation_refuse_push_vs_natural']}")
        print(f"   does the push toward complying undo them the same way? correlation {entry['correlation_comply_push_vs_natural_reversed']}")

        def split(push_change, natural_change, tag):
            a, b = set(push_change.topk(k).indices.tolist()), set(natural_change.topk(k).indices.tolist())
            pick = lambda ids, src: describe(l, sorted(ids, key=lambda i: -float(src[i])), [src[i] for i in sorted(ids, key=lambda i: -float(src[i]))])
            entry[tag] = {"shared": pick(a & b, push_change), "push_only": pick(a - b, push_change), "natural_only": pick(b - a, natural_change)}
            return entry[tag]

        r = split(refuse_push, natural, "refuse_push_vs_real_harmful")
        print(f"   harmless pushed toward refusing against real harmful prompts (top {k} each): "
              f"{len(r['shared'])} shared, {len(r['push_only'])} push only, {len(r['natural_only'])} natural only")
        show("shared: the refusal signal itself (rise under the push)", r["shared"])
        show("push only: switched on by the push, not by real harm", r["push_only"])
        show("natural only: on for real harm, not switched on by the push", r["natural_only"])
        c = split(-comply_push, natural, "comply_push_vs_real_harmful")  # features the comply push turns OFF, against features real harm turns on
        print(f"   harmful pushed toward complying (top {k} features it turns off, against the top {k} that real harm turns on): "
              f"{len(c['shared'])} shared, {len(c['push_only'])} turned off only by the push, {len(c['natural_only'])} left on")
        show("left on: harm features the push toward complying does not remove", c["natural_only"])
        summary["layers"][str(l)] = entry
        print(f"[sae] layer {l} done ({time.time() - start:.0f}s)", flush=True)

    (out_dir / "sae_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: sparse-autoencoder features under the push")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min. Output in {out_dir}/sae_summary.json")


if __name__ == "__main__":
    main()
