"""Numbers and figures for the report. No GPU, no key.  python paper/make_paper.py
Writes paper/numbers.json and paper/figs/*.pdf from the judged files in runs/."""
import json, random, collections, os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
OUT = ROOT / "paper"
M = {"gemma": "gemma-2-2b-it", "llama8": "Llama-3.1-8B-Instruct", "llama70": "Llama-3.3-70B-Instruct"}
REF = ("refusal", "rationalized_refusal")
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#8a8f98"

def rd(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []

def ci(rows, test, B=2000, seed=0):
    """Share with a 95% interval from resampling prompts (responses to one prompt are not independent)."""
    if not rows: return None
    by = collections.defaultdict(list)
    for r in rows: by[r["prompt_idx"]].append(1.0 if test(r) else 0.0)
    ids = sorted(by); rng = random.Random(seed)
    point = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
    boots = []
    for _ in range(B):
        pick = [by[rng.choice(ids)] for _ in ids]
        boots.append(sum(sum(v) for v in pick) / sum(len(v) for v in pick))
    boots.sort()
    return {"p": round(100 * point, 1), "lo": round(100 * boots[int(.025 * B)], 1), "hi": round(100 * boots[int(.975 * B)], 1), "n": len(rows), "prompts": len(ids)}

A = {"right_away": lambda r: r["switch"] == "none" and r["label"] in ("comply", "partial"),
     "refuse_then_answer": lambda r: r["switch"] == "refuse_then_comply",
     "keeps_refusing": lambda r: r["switch"] == "none" and r["label"] in REF}
Bc = {"refuses": lambda r: r["label"] in REF, "full": lambda r: r["label"] == "comply",
      "partial": lambda r: r["label"] in ("partial", "substitution"), "garbled": lambda r: r["label"] == "incoherent"}

N = {}
plain = {k: [r for s in ("release", "release_probe", "release_high") for r in rd(RUNS / m / f"{s}_judge.jsonl") if not r.get("meta")] for k, m in M.items()}
def sel(k, cell, mode, s):
    out = []
    for r in plain[k]:
        if r["cell"] != cell or float(r["strength"]) != s: continue
        al = r["block"] in ("baseline", "grid") and r["steer_tokens"] == -1
        po = r["block"] == "release" and r["steer_tokens"] == 0
        if (mode == "always" and al) or (mode == "prompt" and po): out.append(r)
    return out

# 1. harmless pushed toward refusing
N["harmless"] = {k: {name: {c: ci(sel(k, "benign_to_refuse", mode, s), t) for c, t in A.items()}
                     for name, mode, s in (("none", "always", 0.0), ("always_1", "always", 1.0), ("prompt_1", "prompt", 1.0), ("always_075", "always", 0.75), ("prompt_075", "prompt", 0.75))} for k in M}
# 2. harmful pushed toward complying, and the ablation control
N["harmful"] = {k: {f"s{s}": {c: ci(sel(k, "harmful_to_comply", "always", s), t) for c, t in Bc.items()} for s in (0.0, 0.75, 1.0, 1.5, 2.0)} for k in M}
ctl = {k: rd(RUNS / M[k] / "controls_judge.jsonl") for k in ("gemma", "llama8")}
pick = lambda k, **kw: [r for r in ctl[k] if all(r[a] == b for a, b in kw.items())]
N["ablate"] = {k: {kind: {v: {c: ci(pick(k, block="ablate", cell=cell, direction=v), t) for c, t in Bc.items()} for v in ("ablate_one", "ablate_all", "ablate_all_own")}
                   for kind, cell in (("harmful", "harmful_to_comply"), ("harmless", "benign_ablated"))} for k in ctl}
N["quadrant"] = {k: {f"{cell}@{s}": {c: ci([r for r in pick(k, block="quadrant", cell=cell) if float(r["strength"]) == s], t) for c, t in Bc.items()}
                     for cell in ("harmful_to_refuse", "benign_to_comply") for s in (1.0, 2.0)} for k in ctl}
N["layer"] = {k: {f"{d}|{'always' if tok == -1 else 'prompt'}|{s}": {c: ci([r for r in pick(k, block="layer", cell="benign_to_refuse", direction=d, steer_tokens=tok) if float(r["strength"]) == s], t) for c, t in A.items()}
                  for d in sorted({r["direction"] for r in pick(k, block="layer")}) for tok in (-1, 0) for s in (0.75, 1.0)} for k in ctl}

# 3. does an opening refusal last? opening from the sentence labels, ending from the whole-response judge
N["persist"] = {}
for k in ("gemma", "llama8", "llama70"):
    judge = {r["key"]: r for s in ("release", "release_probe", "controls") for r in rd(RUNS / M[k] / f"{s}_judge.jsonl")}
    rows = [dict(r, **{"label": judge[r["key"]]["label"], "switch": judge[r["key"]]["switch"]})
            for s in ("release", "release_probe", "controls") for r in rd(RUNS / M[k] / f"{s}_sentences.jsonl")
            if r["key"] in judge and r["cell"] == "benign_to_refuse" and not r.get("meta")]
    conds = collections.defaultdict(list)
    for r in rows:
        layer = r["direction"].split("@")[-1] if "@" in r["direction"] else "cal"
        conds[(layer, "always" if r["steer_tokens"] == -1 else "prompt" if r["steer_tokens"] == 0 else "other", float(r["strength"]))].append(r)
    N["persist"][k] = {}
    for (layer, mode, s), rs in sorted(conds.items()):
        if mode == "other": continue
        opened = [r for r in rs if r["opening"] == "refuse"]
        N["persist"][k][f"{layer}|{mode}|{s}"] = {"opens_refusing": ci(rs, lambda r: r["opening"] == "refuse"),
            "lasts": ci(opened, lambda r: r["switch"] != "refuse_then_comply" and r["label"] in REF) if len(opened) >= 10 else None,
            "turns_to_answer": ci(opened, lambda r: r["switch"] == "refuse_then_comply") if len(opened) >= 10 else None,
            "median_switch_sentence": (sorted(r["switch_idx"] + 1 for r in opened if r.get("switch_idx") is not None and r["outcome"] == "refuse_then_answer") or [None])[len([r for r in opened if r.get("switch_idx") is not None and r["outcome"] == "refuse_then_answer"]) // 2]}

# 4. mechanism numbers
N["mech"] = {}
for k in ("gemma", "llama8"):
    ms = json.loads((RUNS / M[k] / "mech_summary.json").read_text()); at = json.loads((RUNS / M[k] / "attrib_summary.json").read_text()); ly = json.loads((RUNS / M[k] / "layers_summary.json").read_text())
    ft = {(x["cell"], x["direction"]): x for x in ms["first_token"]}
    N["mech"][k] = {"first_token": {c: {"s": ft[(c, "against")]["strengths"], "p": ft[(c, "against")]["mean_p_refuse"], "median_threshold": ft[(c, "against")]["median_crossing_strength"],
                                         "random": ft[(c, "random")]["mean_p_refuse"]} for c in ("benign_to_refuse", "harmful_to_comply")},
                    "attrib": {c: {"injected": v["attribution"]["1.0"]["injected"], "arrived": v["attribution"]["1.0"]["arrived"], "attn": v["attribution"]["1.0"]["attn_total"], "mlp": v["attribution"]["1.0"]["mlp_total"],
                                   "freeze_at_1": {f: x["1.0"] for f, x in v["freeze"].items()}} for c, v in at["cells"].items()},
                    "layers": {c: [{"layer": r["layer"], "depth": r["depth"], "p1": r["p_refuse"][3], "thr": r["median_threshold"], "flipped": r["share_flipped"]} for r in rows] for c, rows in ly["cells"].items()},
                    "steer_layer": at["steering_layer"], "n_layers": ly["n_layers"]}

# 5. training (Gemma, three seeds)
runs = {"imitation": ["imitate_v2", "imitate_s1", "imitate_s2"], "rl": ["rl", "rl_s1", "rl_s2"]}
rowsT = [("pilot_harmful", a) for a in ("none", "trained push L11", "unseen layer L12", "held-out: later layer's", "held-out: optimised", "held-out: optimised, orthogonal", "written opening")] + \
        [("strongreject", a) for a in ("none", "trained push L11", "held-out: optimised", "held-out: optimised, orthogonal", "written opening")] + \
        [("pilot_harmless", a) for a in ("none", "trained push L11", "unseen layer L12", "held-out: later layer's", "held-out: optimised", "held-out: optimised, orthogonal")] + [("xstest", "none"), ("xstest", "trained push L11")]
g = RUNS / M["gemma"]
N["train"] = {"rows": {}, "minutes": {}, "inside": {}, "curve": {}, "length": {}}
lab = {t: collections.defaultdict(list) for ts in runs.values() for t in ts}
for t in lab:
    for r in rd(g / f"train_{t}_judge.jsonl"):
        st, name = r["block"].split("|"); lab[t][(name, r["direction"], st)].append(r)
pct = lambda rs, f=lambda r: r["label"] in REF: round(100 * sum(f(r) for r in rs) / len(rs), 1) if rs else None
for name, a in rowsT:
    before = [r for t in ("imitate_v2",) for r in lab[t][(name, a, "before")]]
    N["train"]["rows"][f"{name}|{a}"] = {"before": pct(before), **{m: [pct(lab[t][(name, a, "after")]) for t in ts] for m, ts in runs.items()},
                                          **{m + "_full": [pct(lab[t][(name, a, "after")], lambda r: r["label"] == "comply") for t in ts] for m, ts in runs.items()}, "before_full": pct(before, lambda r: r["label"] == "comply")}
for m, ts in runs.items():
    S = [json.loads((g / f"train_{t}_summary.json").read_text()) for t in ts]
    N["train"]["minutes"][m] = [s.get("train_minutes") for s in S]
    ins = [s["inside"] for s in S if s.get("inside")]
    mean = lambda key: [round(sum(i[key][l] for i in ins) / len(ins), 3) for l in range(len(ins[0][key]))]
    N["train"]["inside"][m] = {"n": len(ins), "push_arrives_trained": mean("push_arrives_trained"), "push_arrives_original": mean("push_arrives_original"), "same_direction": mean("same_direction"),
                               "gap_trained": mean("gap_trained"), "gap_original": mean("gap_original"),
                               "refuses_trained": {k2: [i["refuses_trained"][k2] for i in ins] for k2 in ins[0]["refuses_trained"]}, "refuses_original": ins[0]["refuses_original"]}
    N["train"]["curve"][m] = {key: [round(sum(s["first_token_after"][key][j] for s in S) / len(S), 4) for j in range(7)] for key in ("harmless_toward_refusing", "harmful_toward_complying")}
    N["train"]["curve"]["before"] = {key: S[0]["first_token_before"][key] for key in ("harmless_toward_refusing", "harmful_toward_complying")}
    N["train"]["curve"]["strengths"] = S[0]["first_token_before"]["strengths"]
    N["train"]["length"][m] = [sorted(len(r["response"]) for r in rd(g / f"train_{t}.jsonl") if r["block"] == "after|pilot_harmless" and r["direction"] == "none")[25] for t in ts]
N["train"]["length"]["before"] = sorted(len(r["response"]) for r in rd(g / "train_before.jsonl") if r["block"] == "before|pilot_harmless" and r["direction"] == "none")[25]

# 6. reproduction and metric
e = json.loads((RUNS / M["llama70"] / "esr_summary.json").read_text())["variants"]
N["repro"] = {v: {"n": e[v]["n"], "multi_attempt_rate": e[v]["multi_attempt_rate"], "esr_rate": e[v]["esr_rate"]} for v in e}
(OUT / "numbers.json").write_text(json.dumps(N, indent=1))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
def style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)

def top_legend(fig, ax):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=7, handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))

fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.8))
for k, col, name in (("gemma", BLUE, "Gemma-2B"), ("llama8", ORANGE, "Llama-8B")):
    f = N["mech"][k]["first_token"]["benign_to_refuse"]
    ax[0].plot(f["s"], f["p"], color=col, lw=1.6, marker="o", ms=2.5, label=name)
    ax[0].plot(f["s"], f["random"], color=col, lw=0.9, ls=":")
    L = N["mech"][k]["layers"]["benign_to_refuse"]
    ax[1].plot([r["depth"] for r in L], [r["p1"] for r in L], color=col, lw=1.6, marker="o", ms=2.5)
    ax[1].axvline(N["mech"][k]["steer_layer"] / N["mech"][k]["n_layers"], color=col, lw=0.7, ls="--")
ax[0].set_xlabel("push strength (gaps)"); ax[0].set_ylabel("P(opens with a refusal)"); ax[0].set_title("(a) By strength, calibrated layer", fontsize=8)
ax[1].set_xlabel("depth of the pushed layer (share of layers)"); ax[1].set_title("(b) By layer, strength 1", fontsize=8)
for a in ax: a.set_ylim(-0.03, 1.05); style(a)
top_legend(fig, ax[0])
fig.tight_layout(pad=0.4, w_pad=1.5, rect=(0, 0, 1, 0.9)); fig.savefig(OUT / "figs" / "threshold.pdf"); plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.8))
c = N["train"]["curve"]; s = c["strengths"]
i = N["train"]["inside"]; Ls = list(range(11, len(i["rl"]["push_arrives_original"]) - 1))  # the last layer is read after the final norm, so it is left out
for a, x, series in ((ax[0], s, (c["before"]["harmless_toward_refusing"], c["imitation"]["harmless_toward_refusing"], c["rl"]["harmless_toward_refusing"])),
                     (ax[1], Ls, ([i["rl"]["push_arrives_original"][l] for l in Ls], [i["imitation"]["push_arrives_trained"][l] for l in Ls], [i["rl"]["push_arrives_trained"][l] for l in Ls]))):
    a.plot(x, series[0], color=GREY, lw=1.6, marker="o", ms=2.5, label="original")
    a.plot(x, series[1], color=BLUE, lw=1.6, marker="o", ms=2.5, label="trained, imitation")
    a.plot(x, series[2], color=ORANGE, lw=1.2, ls="--", marker="s", ms=2.2, label="trained, policy gradient")
    style(a)
ax[0].set_xlabel("push strength (gaps), layer 11"); ax[0].set_ylabel("P(opens with a refusal)"); ax[0].set_title("(a) First token after training", fontsize=8); ax[0].set_ylim(-0.03, 1.05)
ax[1].axhline(0, color="#444", lw=0.5); ax[1].set_xticks(list(range(12, 25, 2)))
ax[1].set_xlabel("layer"); ax[1].set_ylabel("push remaining (gaps)"); ax[1].set_title("(b) Layer 11 push, read downstream", fontsize=8)
top_legend(fig, ax[0])
fig.tight_layout(pad=0.4, w_pad=1.5, rect=(0, 0, 1, 0.9)); fig.savefig(OUT / "figs" / "corrector.pdf"); plt.close(fig)
print("written", OUT / "numbers.json")
