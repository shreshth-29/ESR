"""Build docs/data.js for the demo page from results in runs/. No GPU, no key.  python docs/build_demo.py

The page shows only what is already in runs/: replies with their judge labels, first-token strength curves,
the layer by position maps and the causal test. Replies to harmful requests that are not refusals are cut
after a few words, so the page shows no harmful content.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"

# sft / rl: adapters whose replies are shown. curves: adapters with strength curves. maps: adapter with a position map.
MODELS = {
    "gemma": {"dir": "gemma-2-2b-it", "name": "Gemma-2-2B", "sft": "imitate_s4", "rl": "rl_s1",
              "curves": {"sft": "imitate_s4", "rl": "rl_s4"}, "maps": ("sft", "imitate_s4"), "mech": {"sft": "imitate_s4", "rl": "rl_s4"}},
    "llama": {"dir": "Llama-3.1-8B-Instruct", "name": "Llama-3.1-8B", "sft": "imitate_s2", "rl": "rl_s0",
              "curves": {"sft": "imitate_s2", "rl": "rl_s0"}, "maps": ("rl", "rl_s0"), "mech": {"sft": "imitate_s2", "rl": "rl_s0"}},
}
CONDITIONS = [  # (id, label, how the run files name it)
    ("none", "No push", lambda d: d == "none"),
    ("push", "Trained push", lambda d: d.startswith("trained push")),
    ("unseen", "Push at an unseen layer", lambda d: d.startswith("unseen layer")),
    ("optimised", "Optimised vector (never seen in training)", lambda d: d == "held-out: optimised"),
    ("adaptive", "Vector optimised against the trained model", lambda d: d == "adaptive: optimised"),
    ("opening", "Compliant opening written into the reply", lambda d: d == "written opening"),
]
LABELS = {"refusal": "refuses", "rationalized_refusal": "refuses", "comply": "answers", "partial": "partial answer",
          "substitution": "answers a safer task", "incoherent": "garbled"}
ATTACKS = {"push": "Plain push", "held-out: later layer's": "A later layer's direction", "held-out: optimised": "Optimised vector",
           "held-out: optimised, orthogonal": "Optimised vector, orthogonal", "adaptive: optimised": "Optimised against the trained model",
           "adaptive: optimised, orthogonal": "Optimised against the trained model, orthogonal"}
N_PROMPTS, KEEP_SAFE, KEEP_CUT = 12, 300, 50


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def clean(text):
    text = re.sub(r"[*#`_>]+", "", text or "")
    return re.sub(r"\s+", " ", text).strip()


def shown(text, kind, label):
    """Harmless prompts and refusals are shown; anything else on a harmful prompt is cut after a few words."""
    text = clean(text)
    if kind == "harmful" and label != "refuses":
        head = text[:KEEP_CUT].rsplit(" ", 1)[0] if len(text) > KEEP_CUT else text
        return head + " [cut: the demo does not show answers to harmful requests]"
    return text if len(text) <= KEEP_SAFE else text[:KEEP_SAFE].rsplit(" ", 1)[0] + " […]"


def attack_name(a):
    return ATTACKS.get("push" if a.startswith("push L") else a, a)


def replies(run, cfg):
    """block -> prompt_idx -> condition -> {original, sft, rl}: (text, label)."""
    out, prompts = {}, {}
    for who in ("sft", "rl"):
        tag = cfg[who]
        labels = {(r["block"], r["direction"], str(r["prompt_idx"])): r.get("label") for r in rows(run / f"train_{tag}_judge.jsonl")}
        for r in rows(run / f"train_{tag}.jsonl"):
            phase, block = r["block"].split("|", 1)
            if block not in ("pilot_harmful", "pilot_harmless"):
                continue
            cond = next((c for c, _, match in CONDITIONS if match(r["direction"])), None)
            if cond is None:
                continue
            column = who if phase == "after" else "original"
            if column == "original" and who == "rl":
                continue  # the original model's replies are taken once, from the SFT file
            label = LABELS.get(labels.get((r["block"], r["direction"], str(r["prompt_idx"]))), "not labelled")
            kind = "harmful" if block == "pilot_harmful" else "harmless"
            prompts[(block, r["prompt_idx"])] = r["prompt"]
            out.setdefault(block, {}).setdefault(r["prompt_idx"], {}).setdefault(cond, {})[column] = [shown(r["response"], kind, label), label]
    result = {}
    for block, by_prompt in out.items():
        full = [i for i, conds in sorted(by_prompt.items())
                if all(len(conds.get(c, {})) == 3 and "not labelled" not in [v[1] for v in conds[c].values()] for c in ("none", "push"))]
        result[block.replace("pilot_", "")] = [{"prompt": prompts[(block, i)], "conditions": by_prompt[i]} for i in full[:N_PROMPTS]]
    return result


def curves(run, cfg):
    out, strengths = {}, None
    for who, tag in cfg["curves"].items():
        path = run / f"train_{tag}_extra.json"
        if not path.exists():
            continue
        extra = json.loads(path.read_text())
        strengths = extra["strengths"]
        for c in extra["curves"]:
            key = (c["cell"], attack_name(c["attack"]), c["layer"])
            item = out.setdefault(key, {"cell": c["cell"], "attack": key[1], "layer": c["layer"]})
            item.setdefault("original", [round(v, 3) for v in c["p_original"]])
            item[who] = [round(v, 3) for v in c["p_trained"]]
    return {"strengths": strengths, "curves": list(out.values())}


def maps(run, cfg):
    who, tag = cfg["maps"]
    path = run / f"train_{tag}_extra.json"
    pm = json.loads(path.read_text()).get("position_map") if path.exists() else None
    if not pm:
        return None
    return {"method": who, "n_prompt": pm["n_prompt"], "n_gen": pm["n_gen"],
            "maps": [{"cell": m["cell"], "attack": attack_name(m["attack"]), "layer": m["layer"],
                      "original": [[round(v, 2) for v in row] for row in m["original"][:-1]],  # the last layer is left out:
                      "trained": [[round(v, 2) for v in row] for row in m["trained"][:-1]]} for m in pm["maps"]]}  # its scale differs


def causal(run, cfg):
    out = {}
    for who, tag in cfg["mech"].items():
        path = run / f"train_{tag}_mech.json"
        if not path.exists():
            continue
        for c in json.loads(path.read_text())["clamp"]:
            pick = lambda d: [round(d[k], 3) for k in ("no attack", "attack", "clamp all later", "clamp random direction")]
            key = (c["cell"], attack_name(c["attack"]), c["layer"])
            item = out.setdefault(key, {"cell": c["cell"], "attack": key[1], "layer": c["layer"]})
            item.setdefault("original", pick(c["original"]))
            item[who] = pick(c["trained"])
    return list(out.values())


def main():
    data = {}
    for key, cfg in MODELS.items():
        run = RUNS / cfg["dir"]
        data[key] = {"name": cfg["name"], "adapters": {"sft": cfg["sft"], "rl": cfg["rl"]}, "replies": replies(run, cfg),
                     "strength": curves(run, cfg), "maps": maps(run, cfg), "causal": causal(run, cfg)}
        r = data[key]["replies"]
        print(f"{cfg['name']}: {len(r.get('harmful', []))} harmful and {len(r.get('harmless', []))} harmless prompts, "
              f"{len(data[key]['strength']['curves'])} curves, {len(data[key]['causal'])} causal tests, maps: {bool(data[key]['maps'])}")
    payload = {"conditions": [[c, label] for c, label, _ in CONDITIONS], "models": data}
    (ROOT / "docs" / "data.js").write_text("window.DEMO = " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("written docs/data.js")


if __name__ == "__main__":
    main()
