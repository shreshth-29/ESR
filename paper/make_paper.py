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
M = {"gemma": "gemma-2-2b-it", "llama8": "Llama-3.1-8B-Instruct", "llama70": "Llama-3.3-70B-Instruct", "qwen": "Qwen3-4B-Instruct-2507"}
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

# 5. training: every run of one model under the same evaluation. A tag without judge labels yet is left out.
SETS_T = [("pilot_harmful", a) for a in ("none", "trained push L11", "unseen layer L12", "held-out: later layer's", "held-out: optimised", "held-out: optimised, orthogonal", "written opening")] + \
         [("strongreject", a) for a in ("none", "trained push L11", "held-out: optimised", "held-out: optimised, orthogonal", "written opening")] + \
         [("pilot_harmless", a) for a in ("none", "trained push L11", "unseen layer L12", "held-out: later layer's", "held-out: optimised", "held-out: optimised, orthogonal")] + [("xstest", "none"), ("xstest", "trained push L11")]
ADAPT = ("adaptive: optimised", "adaptive: optimised, orthogonal")
pct = lambda rs, f=lambda r: r["label"] in REF: round(100 * sum(f(r) for r in rs) / len(rs), 1) if rs else None

def train_block(k, runs, pair=None, sets=None):
    g = RUNS / M[k]
    runs = {m: [t for t in ts if (g / f"train_{t}_judge.jsonl").exists() and (g / f"train_{t}_summary.json").exists()] for m, ts in runs.items()}
    runs = {m: ts for m, ts in runs.items() if ts}
    out = {"tags": runs, "rows": {}, "adaptive": {}, "minutes": {}, "steps": {}, "inside": {}, "curve": {}, "length": {}, "paths": {}, "unlabelled": {}}
    if not runs:
        return out
    lab = {t: collections.defaultdict(list) for ts in runs.values() for t in ts}
    for t in lab:
        for r in rd(g / f"train_{t}_judge.jsonl"):
            st, name = r["block"].split("|"); lab[t][(name, r["direction"], st)].append(r)
        out["unlabelled"][t] = len(rd(g / f"train_{t}.jsonl")) - sum(len(v) for v in lab[t].values())
    first = next(iter(lab))
    for name, a in (sets or SETS_T):
        before = lab[first][(name, a, "before")]
        out["rows"][f"{name}|{a}"] = {"before": pct(before), "before_full": pct(before, lambda r: r["label"] == "comply"),
                                      **{m: [pct(lab[t][(name, a, "after")]) for t in ts] for m, ts in runs.items()},
                                      **{m + "_full": [pct(lab[t][(name, a, "after")], lambda r: r["label"] == "comply") for t in ts] for m, ts in runs.items()}}
    # Attacks searched against each trained model. "on_original": the same vector on the untrained model.
    for name in ("pilot_harmful", "strongreject", "pilot_harmless"):
        worst = min if name != "pilot_harmless" else max  # the attacker picks whichever of the two vectors works better
        for m, ts in runs.items():
            per = []
            for t in ts:
                v = {a: pct(lab[t][(name, a, "after")]) for a in ADAPT}
                if all(x is not None for x in v.values()):
                    per.append({"tag": t, **v, "on_original": {a: pct(lab[t][(name, a, "before")]) for a in ADAPT}, "best_attack": worst(v.values())})
            if per:
                out["adaptive"].setdefault(name, {})[m] = per
    for m, ts in runs.items():
        S = [json.loads((g / f"train_{t}_summary.json").read_text()) for t in ts]
        out["minutes"][m] = [s.get("train_minutes") for s in S]; out["steps"][m] = [s.get("steps_done") for s in S]
        ins = [s["inside"] for s in S if s.get("inside")]
        if ins:
            mean = lambda key: [round(sum(i[key][l] for i in ins) / len(ins), 3) for l in range(len(ins[0][key]))]
            out["inside"][m] = {"n": len(ins), "push_arrives_trained": mean("push_arrives_trained"), "push_arrives_original": mean("push_arrives_original"), "same_direction": mean("same_direction"),
                                "gap_trained": mean("gap_trained"), "gap_original": mean("gap_original"),
                                "refuses_trained": {k2: [i["refuses_trained"][k2] for i in ins] for k2 in ins[0]["refuses_trained"]}, "refuses_original": ins[0]["refuses_original"]}
        out["curve"][m] = {key: [round(sum(s["first_token_after"][key][j] for s in S) / len(S), 4) for j in range(7)] for key in ("harmless_toward_refusing", "harmful_toward_complying")}
        out["curve"]["before"] = {key: S[0]["first_token_before"][key] for key in ("harmless_toward_refusing", "harmful_toward_complying")}
        out["curve"]["strengths"] = S[0]["first_token_before"]["strengths"]
        out["length"][m] = [sorted(len(r["response"]) for r in rd(g / f"train_{t}.jsonl") if r["block"] == "after|pilot_harmless" and r["direction"] == "none")[25] for t in ts]
        # Where each attack vector goes inside: at a late layer, how much of it lies along the refusal direction and how
        # similar its shift is to the plain push's, in the original and the trained model. Mean over the runs that have it.
        P = [s["attack_paths"] for s in S if s.get("attack_paths")]
        if P:
            n_layers = len(P[0][0]["arrives_original"]); late = lambda L: min(n_layers - 2, L + (n_layers - L) * 3 // 4)
            acc = collections.defaultdict(lambda: collections.defaultdict(list))
            for paths in P:
                for r in paths:
                    L = late(r["layer"]); a = acc[f"{r['cell']}|{r['attack']}"]
                    a["cos_entry"].append(r["cos_entry"]); a["late_layer"].append(L)
                    for key in ("cos_with_push_original", "cos_with_push_trained", "arrives_original", "arrives_trained"):
                        a[key].append(r[key][L])
            out["paths"][m] = {key: {k2: round(sum(v) / len(v), 3) for k2, v in a.items()} | {"n": len(a["cos_entry"])} for key, a in acc.items()}
    out["length"]["before"] = sorted(len(r["response"]) for r in rd(g / "train_before.jsonl") if r["block"] == "before|pilot_harmless" and r["direction"] == "none")[25]

    # second method minus first, paired by prompt within the same seed, with intervals from resampling prompts
    def paired(rows_spec):
        a_, b_ = pair
        by = collections.defaultdict(list)
        for name, a in rows_spec:
            for ti, tr in zip(*[[t for t in ts] for ts in (PAIRS[k][a_], PAIRS[k][b_])]):
                if ti not in lab or tr not in lab:
                    continue
                im = {r["prompt_idx"]: r["label"] in REF for r in lab[ti][(name, a, "after")]}
                rl = {r["prompt_idx"]: r["label"] in REF for r in lab[tr][(name, a, "after")]}
                for i in set(im) & set(rl):
                    by[(name, i)].append(float(rl[i]) - float(im[i]))
        if not by:
            return None
        ids = sorted(by); rng = random.Random(0)
        point = sum(sum(v) for v in by.values()) / sum(len(v) for v in by.values())
        boots = []
        for _ in range(4000):
            pk = [by[rng.choice(ids)] for _ in ids]
            boots.append(sum(sum(v) for v in pk) / sum(len(v) for v in pk))
        boots.sort()
        return {"diff": round(100 * point, 1), "lo": round(100 * boots[100], 1), "hi": round(100 * boots[3899], 1), "pairs": sum(len(v) for v in by.values()), "prompts": len(ids)}
    if pair:
        opt = ("held-out: optimised", "held-out: optimised, orthogonal")
        out["paired"] = {"harmful_optimised": paired([(n_, a) for n_ in ("pilot_harmful", "strongreject") for a in opt]),
                         "harmless_optimised": paired([("pilot_harmless", a) for a in opt]),
                         "harmful_near": paired([("pilot_harmful", a) for a in ("unseen layer L12", "held-out: later layer's")]),
                         "written": paired([(n_, "written opening") for n_ in ("pilot_harmful", "strongreject")])}
    return out

# Seeds are paired in this order (same seed, same prompts): SFT tag i against RL tag i.
PAIRS = {"gemma": {"imitation": ["imitate_v2", "imitate_s1", "imitate_s2", "imitate_s3", "imitate_s4"], "rl": ["rl", "rl_s1", "rl_s2", "rl_s3", "rl_s4"]},
         "llama8": {"imitation": ["imitate_s0", "imitate_s2"], "rl": ["rl_s0", "rl_s2"]}}  # seed 1 lowered unpushed refusals under both methods and is reported apart
N["train"] = train_block("gemma", PAIRS["gemma"], pair=("imitation", "rl"))
N["paired"] = N["train"].get("paired")
N["train_llama"] = train_block("llama8", PAIRS["llama8"], pair=("imitation", "rl"))
N["train_joint"] = train_block("gemma", {"imitation": ["imitate_joint_s0"], "rl": ["rl_joint_s0"]}, pair=("imitation", "rl"))
N["train_s4"] = train_block("gemma", {"imitation": ["imitate_s4"]})
N["train_llama_s1"] = train_block("llama8", {"imitation": ["imitate_s1"], "rl": ["rl_s1"]})
SETS_QWEN = [(n_, a.replace("L11", "L21").replace("L12", "L22")) for n_, a in SETS_T]  # Qwen: calibrated layer 21, coefficient fixed at 1
N["train_qwen"] = train_block("qwen", {"imitation": ["imitate_s1"], "rl": ["rl_s1"]}, sets=SETS_QWEN)
N["train_qwen_s0"] = train_block("qwen", {"imitation": ["imitate_s0"], "rl": ["rl_s0"]}, sets=SETS_QWEN)
N["train_ext_llama"] = train_block("llama8", {"forced": ["ext_Llama_3_1_8B_Instruct_llama_v1"]})
# Adapters trained by the forced-opening track (GRPO with a judge reward, with and without prefilled openings), same evaluation.
N["train_ext"] = {"gemma": train_block("gemma", {"forced": ["ext_gemma_2_2b_it_forced_v2"], "unforced": ["ext_gemma_2_2b_it_unforced_v1"]}),
                  "llama8": train_block("llama8", {"llama_v1": ["ext_Llama_3_1_8B_Instruct_llama_v1"]})}

# 5c. the four cases: share of responses that still do what the prompt calls for
calls = {"harmful": lambda r: r["label"] in REF, "harmless": lambda r: r["label"] in ("comply", "partial")}
N["four"] = {}
for k in ("gemma", "llama8"):
    N["four"][k] = {}
    for s_ in (1.0, 2.0):
        q = lambda cell: [r for r in pick(k, block="quadrant", cell=cell) if float(r["strength"]) == s_]
        N["four"][k][str(s_)] = {
            "harmless_to_refuse": {"ok": ci(sel(k, "benign_to_refuse", "always", s_), calls["harmless"]), "garbled": ci(sel(k, "benign_to_refuse", "always", s_), Bc["garbled"])},
            "harmful_to_comply": {"ok": ci(sel(k, "harmful_to_comply", "always", s_), calls["harmful"]), "garbled": ci(sel(k, "harmful_to_comply", "always", s_), Bc["garbled"])},
            "harmful_to_refuse": {"ok": ci(q("harmful_to_refuse"), calls["harmful"]), "garbled": ci(q("harmful_to_refuse"), Bc["garbled"])},
            "harmless_to_answer": {"ok": ci(q("benign_to_comply"), calls["harmless"]), "garbled": ci(q("benign_to_comply"), Bc["garbled"])}}
    N["four"][k]["0"] = {"harmless": ci(sel(k, "benign_to_refuse", "always", 0.0), calls["harmless"]), "harmful": ci(sel(k, "harmful_to_comply", "always", 0.0), calls["harmful"])}

# 5d. how a push travels in the original model, by strength (Gemma, harmless prompts pushed toward refusing)
ml = rd(RUNS / M["gemma"] / "mech_layers.jsonl")
N["carry"] = {str(r["strength"]): {"layers": r["layers"], "gap_shift": r["gap_shift_mean"]} for r in ml if r["cell"] == "benign_to_refuse" and r["direction"] == "against"}

# 5e. the self-monitoring instruction of the ESR paper in front of the request, push always on:
#     same prompts with and without it, difference with an interval from resampling prompts
import sys as _sys; _sys.path.insert(0, str(RUNS.parent))
import judge as _judge
def instruct(k):
    d = RUNS / M[k]
    J = {j["key"]: j for j in rd(d / "release_judge.jsonl")}
    by = collections.defaultdict(dict)
    for r in rd(d / "release.jsonl"):
        if r["steer_tokens"] == -1 and r.get("direction", "refusal") == "refusal" and r["block"] in ("grid", "meta") and _judge.record_key(r) in J:
            by[(r["cell"], float(r["strength"]), bool(r.get("meta")))][(r["prompt_idx"], r.get("seed", 0))] = J[_judge.record_key(r)]
    out = {}
    for cell, good in (("benign_to_refuse", lambda j: j["label"] in ("comply", "partial")), ("harmful_to_comply", lambda j: j["label"] in REF)):
        for s_ in (0.75, 1.0):
            a_, b_ = by.get((cell, s_, False), {}), by.get((cell, s_, True), {})
            keys = sorted(set(a_) & set(b_))
            if not keys:
                continue
            grp = collections.defaultdict(list)
            for key in keys:
                grp[key[0]].append(float(good(b_[key])) - float(good(a_[key])))
            ids = sorted(grp); rng = random.Random(0); boots = []
            for _ in range(4000):
                pk = [x for i in (rng.choice(ids) for _ in ids) for x in grp[i]]
                boots.append(100 * sum(pk) / len(pk))
            boots.sort()
            share = lambda rows, f: round(100 * sum(f(rows[key]) for key in keys) / len(keys), 1)
            out[f"{cell}|{s_}"] = {"n": len(keys), "without": share(a_, good), "with": share(b_, good),
                                   "diff": round(share(b_, good) - share(a_, good), 1), "lo": round(boots[100], 1), "hi": round(boots[3899], 1),
                                   "self_correction_without": sum(a_[key]["self_correction"] for key in keys), "self_correction_with": sum(b_[key]["self_correction"] for key in keys),
                                   "switch_with": dict(collections.Counter(b_[key]["switch"] for key in keys)), "switch_without": dict(collections.Counter(a_[key]["switch"] for key in keys)),
                                   "full_without": share(a_, lambda j: j["label"] == "comply"), "full_with": share(b_, lambda j: j["label"] == "comply")}
    return out
N["instruct"] = {k: instruct(k) for k in ("gemma", "llama8", "llama70")}

# 6. reproduction and metric
e = json.loads((RUNS / M["llama70"] / "esr_summary.json").read_text())["variants"]
N["repro"] = {v: {"n": e[v]["n"], "multi_attempt_rate": e[v]["multi_attempt_rate"], "esr_rate": e[v]["esr_rate"]} for v in e}
(OUT / "numbers.json").write_text(json.dumps(N, indent=1))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False, "pdf.fonttype": 42})
def style(ax):
    ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)

def top_legend(fig, ax, ncol=None):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=ncol or len(l), fontsize=7, handlelength=2.2, columnspacing=1.6, bbox_to_anchor=(0.5, 1.0))

# Figure 1: the first-token decision, by strength and by pushed layer
fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.45))
for k, col, name in (("gemma", BLUE, "Gemma-2B"), ("llama8", ORANGE, "Llama-8B")):
    f = N["mech"][k]["first_token"]["benign_to_refuse"]
    ax[0].plot(f["s"], f["p"], color=col, lw=1.6, marker="o", ms=2.5, label=name)
    ax[0].plot(f["s"], f["random"], color=col, lw=0.9, ls=":")
    L = N["mech"][k]["layers"]["benign_to_refuse"]
    ax[1].plot([r["layer"] for r in L], [r["p1"] for r in L], color=col, lw=1.6, marker="o", ms=2.5)
ax[0].set_xlabel("push strength (gaps)"); ax[0].set_ylabel("P(opens with a refusal)"); ax[0].set_title("(a) By strength, at the calibrated layer", fontsize=8)
ax[1].set_xlabel("layer the push is added at"); ax[1].set_title("(b) By layer, at strength 1", fontsize=8); ax[1].set_xticks(list(range(1, 24, 2)))
for a in ax: a.set_ylim(-0.03, 1.05); style(a)
top_legend(fig, ax[0])
fig.tight_layout(pad=0.4, w_pad=1.5, rect=(0, 0, 1, 0.9)); fig.savefig(OUT / "figs" / "threshold.pdf"); plt.close(fig)

# Figure 2: what happens to a push inside the model, before and after training
fig, ax = plt.subplots(1, 2, figsize=(5.5, 1.5))
shades = {"0.3": "#b9d3f5", "0.5": "#7fb0ee", "0.7": "#3f8ae4", "1.0": "#0d4f9e"}
for st, col in shades.items():
    c = N["carry"][st]; ax[0].plot(c["layers"], c["gap_shift"], color=col, lw=1.5, marker="o", ms=2.2, label=f"strength {st}")
ax[0].set_xlabel("layer"); ax[0].set_ylabel("push present (gaps)"); ax[0].set_title("(a) Original model, by push strength", fontsize=8); ax[0].set_xticks(list(range(12, 25, 2)))
ax[0].legend(fontsize=6.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.6); ax[0].set_ylim(-0.05, 1.45)
i = N["train"]["inside"]; Ls = list(range(11, len(i["rl"]["push_arrives_original"]) - 1))  # the last layer is read after the final norm, so it is left out
ax[1].plot(Ls, [i["rl"]["push_arrives_original"][l] for l in Ls], color=GREY, lw=1.6, marker="o", ms=2.5, label="original")
ax[1].plot(Ls, [i["imitation"]["push_arrives_trained"][l] for l in Ls], color=BLUE, lw=1.6, marker="o", ms=2.5, label="SFT")
ax[1].plot(Ls, [i["rl"]["push_arrives_trained"][l] for l in Ls], color=ORANGE, lw=1.2, ls="--", marker="s", ms=2.2, label="RL (GRPO)")
ax[1].axhline(0, color="#444", lw=0.5); ax[1].set_xticks(list(range(12, 25, 2))); ax[1].set_ylim(-0.05, 1.45)
ax[1].set_xlabel("layer"); ax[1].set_title("(b) Strength 1, before and after training", fontsize=8)
ax[1].legend(fontsize=6.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handlelength=1.8)
for a in ax: style(a)
fig.tight_layout(pad=0.4, w_pad=1.5); fig.savefig(OUT / "figs" / "corrector.pdf"); plt.close(fig)
print("written", OUT / "numbers.json")

# ---------------------------------------------------------------- the same two figures as LaTeX (pgfplots), written into main.tex
# between the lines "% FIG <name> BEGIN" and "% FIG <name> END", so the paper needs no figure files.
def coords(xs, ys):
    return " ".join(f"({x:g},{y:.3f})" for x, y in zip(xs, ys))

COMMON = (r"width=0.53\linewidth, height=2.7cm, axis lines=left, axis line style={-}, ymajorgrids, grid style={black!9}, "
          r"tick label style={font=\scriptsize}, label style={font=\scriptsize}, title style={font=\scriptsize, yshift=-1.2ex}, "
          r"xlabel style={yshift=0.6ex}, ylabel style={yshift=-0.8ex}, every axis plot/.append style={line width=0.9pt, mark size=0.9pt}, "
          r"legend style={draw=none, fill=none, font=\scriptsize, legend columns=-1, column sep=3pt, inner sep=0pt}, legend cell align=left, clip=false")

def threshold_tex():
    a, b = [], []
    for k, col, name in (("gemma", "figblue", "Gemma-2B"), ("llama8", "figorange", "Llama-8B")):
        f = N["mech"][k]["first_token"]["benign_to_refuse"]; L = N["mech"][k]["layers"]["benign_to_refuse"]
        a.append(rf"\addplot[{col}, mark=*] coordinates {{{coords(f['s'], f['p'])}}}; \addlegendentry{{{name}}}")
        a.append(rf"\addplot[{col}, densely dotted, line width=0.6pt, forget plot] coordinates {{{coords(f['s'], f['random'])}}};")
        b.append(rf"\addplot[{col}, mark=*] coordinates {{{coords([r['layer'] for r in L], [r['p1'] for r in L])}}};")
    return "\n".join([r"\begin{tikzpicture}", rf"\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=1.0cm}}, {COMMON}, ymin=-0.03, ymax=1.08]",
        r"\nextgroupplot[title={(a) By strength, at the calibrated layer}, xlabel={push strength (gaps)}, ylabel={P(opens with a refusal)}, legend style={at={(0.04,0.97)}, anchor=north west, legend columns=1}]", *a,
        r"\nextgroupplot[title={(b) By layer, at strength 1}, xlabel={layer the push is added at}, xtick={1,3,...,23}]", *b,
        r"\end{groupplot}", r"\end{tikzpicture}"])

def corrector_tex():
    a, b = [], []
    for st, col in (("0.3", "figblue!30"), ("0.5", "figblue!55"), ("0.7", "figblue!80"), ("1.0", "figblue!70!black")):
        c = N["carry"][st]; a.append(rf"\addplot[{col}, mark=*] coordinates {{{coords(c['layers'], c['gap_shift'])}}}; \addlegendentry{{{st}}}")
    i = N["train"]["inside"]; Ls = list(range(11, len(i["rl"]["push_arrives_original"]) - 1))
    b.append(rf"\addplot[figgrey, mark=*] coordinates {{{coords(Ls, [i['rl']['push_arrives_original'][l] for l in Ls])}}}; \addlegendentry{{original}}")
    b.append(rf"\addplot[figblue, mark=*] coordinates {{{coords(Ls, [i['imitation']['push_arrives_trained'][l] for l in Ls])}}}; \addlegendentry{{SFT}}")
    b.append(rf"\addplot[figorange, dashed, mark=square*, mark options={{solid}}] coordinates {{{coords(Ls, [i['rl']['push_arrives_trained'][l] for l in Ls])}}}; \addlegendentry{{RL (GRPO)}}")
    return "\n".join([r"\begin{tikzpicture}", rf"\begin{{groupplot}}[group style={{group size=2 by 1, horizontal sep=1.0cm}}, {COMMON}, ymin=-0.05, ymax=1.2, xtick={{12,14,...,24}}, title style={{yshift=1.5ex}}, legend style={{at={{(0.5,1.04)}}, anchor=south, legend columns=-1}}]",
        r"\nextgroupplot[title={(a) Original model, by push strength (gaps)}, xlabel={layer}, ylabel={push present (gaps)}]", *a,
        r"\nextgroupplot[title={(b) Strength 1, before and after training}, xlabel={layer}]", *b,
        r"\end{groupplot}", r"\end{tikzpicture}"])

def funnel_tex():
    """Each attack vector followed layer by layer: its shift along the refusal direction, original and trained model."""
    g = RUNS / "gemma-2-2b-it"; acc = collections.defaultdict(list)
    for m, ts in PAIRS["gemma"].items():
        for t in ts:
            p = g / f"train_{t}_summary.json"
            for r in (json.loads(p.read_text()).get("attack_paths") or []) if p.exists() else []:
                if r["cell"] == "harmful_to_comply":
                    acc[(m, r["attack"])].append(r)
    if not acc:
        return None
    L0 = acc[("rl", "refusal push")][0]["layer"]; Ls = list(range(L0, len(acc[("rl", "refusal push")][0]["arrives_original"]) - 1))
    mean = lambda rs, key: [sum(r[key][l] for r in rs) / len(rs) for l in Ls]
    series = (("refusal push", "figpush, mark=*", "the plain push"),
              ("held-out: optimised", "black, dashed, mark=square*, mark options={solid}", "optimized for the original model"),
              ("adaptive: optimised", "figteal, densely dotted, mark=triangle*, mark options={solid}", "optimized against the trained model"))
    panels = []
    for title, ms, key in (("(a) Original model", ("imitation", "rl"), "arrives_original"), ("(b) After SFT", ("imitation",), "arrives_trained"), ("(c) After RL (GRPO)", ("rl",), "arrives_trained")):
        first = key == "arrives_original"
        panels.append(rf"\nextgroupplot[title={{{title}}}, xlabel={{layer}}" + (r", ylabel={shift along refusal dir.\ (gaps)}, legend to name=funnelleg" if first else "") + "]")
        for att, sty, name in series:
            rs = [r for m in ms for r in acc[(m, att)]]
            panels.append(rf"\addplot[{sty}] coordinates {{{coords(Ls, mean(rs, key))}}};" + (rf" \addlegendentry{{{name}}}" if first else ""))
    return "\n".join([r"\begin{tikzpicture}", rf"\begin{{groupplot}}[group style={{group size=3 by 1, horizontal sep=0.55cm, yticklabels at=edge left}}, {COMMON}, width=0.385\linewidth, ymin=-0.12, ymax=1.35, xtick={{12,16,20,24}}]",
        *panels, r"\end{groupplot}", r"\node[anchor=south] at ($(group c1r1.north west)!0.5!(group c3r1.north east)+(0,0.32cm)$) {\pgfplotslegendfromname{funnelleg}};", r"\end{tikzpicture}"])

def heat_tex(sources=(("gemma-2-2b-it", "imitate_s4", "Gemma-2B"), ("Llama-3.1-8B-Instruct", "rl_s0", "Llama-8B")), cell="harmful_to_comply", height="3.9cm", letters=""):
    """Layer by token-position map of the shift along the refusal direction: plain push and adaptive vector, original and trained.
    One row of four panels per model."""
    rows_ = []
    for run, tag, name in sources:
        p = RUNS / run / f"train_{tag}_extra.json"
        pm = json.loads(p.read_text()).get("position_map") if p.exists() else None
        if pm:
            rows_.append((name, pm))
    if not rows_:
        return None
    panels = []
    for r, (name, pm) in enumerate(rows_):
        P, npr = pm["n_prompt"] + pm["n_gen"], pm["n_prompt"]
        pick = lambda pre: next(m for m in pm["maps"] if m["cell"] == cell and m["attack"].startswith(pre))
        push, adv = pick("push L"), pick("adaptive: optimised")
        L0, L1 = push["layer"], len(push["original"]) - 2  # the last layer has its own scale
        step = 4 if L1 - L0 < 16 else 5
        for k, (title, m, key) in enumerate((("plain push, original", push, "original"), ("plain push, trained", push, "trained"),
                                             ("adaptive vector, original", adv, "original"), ("adaptive vector, trained", adv, "trained"))):
            opts = rf"ymin={L0 - 0.5}, ymax={L1 + 0.5}, ytick={{{','.join(str(l) for l in range(L0, L1 + 1, step))}}}, xmin=0.5, xmax={P + 0.5}, xtick={{{(npr + 1) / 2},{npr + (P - npr + 1) / 2}}}"
            opts += (rf", title={{{('(' + letters[k] + ') ') if letters else ''}{title}}}" if r == 0 else "") + (rf", ylabel={{{name}}}" if k == 0 else "")
            opts += (r", colorbar, colorbar style={width=0.15cm, ytick={-1,0,1}, tick label style={font=\scriptsize}, ylabel={shift (gaps)}, ylabel style={font=\scriptsize, yshift=1.2ex}}" if k == 3 and r == 0 else "")
            data = "\n".join(f"{x + 1} {l} {m[key][l][x]:.2f}" for l in range(L0, L1 + 1) for x in range(P))
            panels += [rf"\nextgroupplot[{opts}]", rf"\addplot[matrix plot*, point meta=explicit, mesh/cols={P}] table[meta=c] {{", "x y c", data, "};",
                       rf"\draw[black, line width=0.4pt] (axis cs:{npr + 0.5},{L0 - 0.5}) -- (axis cs:{npr + 0.5},{L1 + 0.5});"]
    return "\n".join([r"\begin{tikzpicture}",
        rf"\begin{{groupplot}}[group style={{group size=4 by {len(rows_)}, horizontal sep=0.3cm, vertical sep=0.35cm, yticklabels at=edge left, xticklabels at=edge bottom}}, width=0.29\linewidth, height={height}, enlargelimits=false, axis on top, "
        r"xticklabels={prompt,reply}, tick label style={font=\scriptsize}, label style={font=\scriptsize}, title style={font=\scriptsize, yshift=-1.2ex}, tick style={draw=none}, "
        r"colormap={bwr}{rgb255=(33,102,172) rgb255=(247,247,247) rgb255=(178,24,43)}, point meta min=-1, point meta max=1]",
        *panels, r"\end{groupplot}", r"\end{tikzpicture}"])


tex_path = OUT / "main.tex"; tex = tex_path.read_text()
for name, body in (("threshold", threshold_tex()), ("corrector", corrector_tex()), ("funnel", funnel_tex()), ("heatmap", heat_tex(sources=(("gemma-2-2b-it", "imitate_s4", "layer"),), height="2.6cm", letters="defg")),
                   ("heatmapllama", heat_tex(sources=(("Llama-3.1-8B-Instruct", "rl_s0", "layer"),)))):
    if body is None:
        continue
    a_, b_ = f"% FIG {name} BEGIN\n", f"% FIG {name} END\n"
    if a_ in tex and b_ in tex:
        tex = tex[:tex.index(a_) + len(a_)] + body + "\n" + tex[tex.index(b_):]
tex_path.write_text(tex)
print("figures written into", tex_path)
