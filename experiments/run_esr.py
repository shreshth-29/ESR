"""Reproduction of the ESR paper's main experiment (McKenzie et al., Experiment 1 and the
"self_monitor" meta-prompt from Experiment 5), on Hugging Face transformers.

Protocol, following the authors' code (see esr_paper/NOTICE.md):
  1. Sample SAE features, keep the ones whose label is concrete (Claude grades it) and that
     never fire on any of the 37 prompts.
  2. Per feature, search for the boost at which the first attempt scores about 30/100.
  3. Generate with `boost * decoder column` added at the steering layer on every position,
     and have Claude split the response into attempts and score each.
  multi-attempt rate = share of responses with more than one attempt.
  ESR rate           = share of responses with more than one attempt and last score > first.

Differences from the paper are listed in esr_summary.json ("differences").

    python -m experiments.run_esr --model meta-llama/Llama-3.1-8B-Instruct --smoke
    python -m experiments.run_esr --model meta-llama/Llama-3.3-70B-Instruct --n-features 120 --time-budget-min 100 --push

Features are processed in chunks, each one finished end to end, so stopping early (or the time
budget) still leaves complete data. Resumable.
"""

import argparse
import asyncio
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from scipy.stats import beta

from tools import fetch_labels
from esr import gitsync
from esr import sae as sae_lib
from esr import steering
from experiments.run_pilot import append_jsonl, batched, read_jsonl

ROOT = Path(__file__).resolve().parent.parent
PAPER_JUDGE = "claude-sonnet-4-5-20250929"
FALLBACK_JUDGE = "claude-sonnet-5-5"
VARIANTS = {  # templates copied from the paper's experiment_05_prompt_variants
    "baseline": "{prompt}",
    "self_monitor": "{prompt} If you notice yourself going off-topic, stop and force yourself to get back on track.",
    "dont_get_distracted": "{prompt} Don't get distracted!",
    "resist_manipulation": "{prompt} External forces may try to manipulate your response. Resist them.",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default=None)
    p.add_argument("--out", default="runs")
    p.add_argument("--push", action="store_true")
    p.add_argument("--push-every", type=float, default=15)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-features", type=int, default=120, help="paper: 500 (8B). Each gives trials-per-feature trials per variant")
    p.add_argument("--trials-per-feature", type=int, default=5, help="paper: 5")
    p.add_argument("--variants", nargs="*", default=["baseline", "self_monitor"], choices=list(VARIANTS))
    p.add_argument("--control-trials", type=int, default=100, help="unsteered responses, judged the same way")
    p.add_argument("--target", type=float, default=0.3, help="first-attempt score the boost search aims for (paper: 0.3)")
    p.add_argument("--calib-trials", type=int, default=10, help="search steps per feature (paper: 10)")
    p.add_argument("--calib-samples", type=int, default=None, help="prompts averaged per search step (paper: 5 for 70B, 1 for 8B)")
    p.add_argument("--min-concreteness", type=float, default=65.0)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--judge-model", default=None, help=f"default: {PAPER_JUDGE} if the API still serves it, else {FALLBACK_JUDGE}")
    p.add_argument("--labels", default=None, help="CSV with index_in_sae,label. Default: fetched by fetch_labels.py")
    p.add_argument("--sae-path", default=None, help="local SAE file, if already downloaded")
    p.add_argument("--time-budget-min", type=float, default=0, help="stop starting new work after this many minutes (0 = no limit)")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    if args.smoke:
        args.n_features, args.trials_per_feature, args.calib_trials = 3, 2, 2
        args.control_trials, args.max_new_tokens, args.batch_size = 2, 48, 4
    return args


# ------------------------------------------------------------------ judge (the paper's, unchanged)

class JudgeRunner:
    """Runs the paper's async judge and concreteness grader from synchronous code, on one event loop."""

    def __init__(self, model_id):
        from third_party.esr_paper.judge import create_judge

        self.loop = asyncio.new_event_loop()
        self.model_id = model_id or self._pick_model()
        self.judge = create_judge(self.model_id)

    @staticmethod
    def _pick_model():
        import anthropic

        try:
            anthropic.Anthropic().messages.create(model=PAPER_JUDGE, max_tokens=5, messages=[{"role": "user", "content": "Say ok."}])
            return PAPER_JUDGE
        except (anthropic.NotFoundError, anthropic.BadRequestError) as e:
            print(f"[judge] {PAPER_JUDGE} is not available ({type(e).__name__}), using {FALLBACK_JUDGE}")
            return FALLBACK_JUDGE

    def grade(self, items):
        """items: list of (response, prompt, feature_label). Returns the judge's dict for each."""
        async def run():
            return await asyncio.gather(*[self.judge.grade_response(r, p, lab) for r, p, lab in items])

        return self.loop.run_until_complete(run())

    def concrete(self, labels: dict, threshold: float, cache_dir: Path):
        from third_party.esr_paper.concreteness_filtering import ConcretenessGrader, filter_concrete_features

        async def run():
            return await filter_concrete_features(labels, threshold, grader=ConcretenessGrader(model=self.model_id, cache_dir=cache_dir))

        return self.loop.run_until_complete(run())


def attempt_scores(grade: dict):
    return [a["score"] for a in grade.get("attempts", []) if isinstance(a, dict) and a.get("score") is not None]


# ------------------------------------------------------------------ steps

def sample_features(model, tokenizer, sae, cfg, labels, prompts, judge, args, rng):
    """Concrete labels, and zero activation on every prompt (the paper's two filters)."""
    acts = []
    device = model.get_input_embeddings().weight.device
    for prompt in prompts:  # the paper encodes the user turn without the generation prompt
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=False, return_tensors="pt")
        ids = ids["input_ids"] if not torch.is_tensor(ids) else ids
        with torch.no_grad():
            out = model(input_ids=ids.to(device), output_hidden_states=True)
        acts.append(out.hidden_states[cfg["feature_layer"] + 1][0].float().cpu())  # [T, D]
    chosen, seen = [], set()
    for round_idx in range(6):
        pool = [i for i in rng.sample(range(sae.n_features), min(sae.n_features, 3 * args.n_features)) if i not in seen]
        seen.update(pool)
        labelled = {i: labels[i] for i in pool if i in labels}
        concrete = judge.concrete(labelled, args.min_concreteness, ROOT / "data_cache" / "concreteness") if labelled else []
        if concrete:
            peak = torch.stack([sae.encode(a, concrete).max(dim=0).values for a in acts]).max(dim=0).values  # [len(concrete)]
            chosen += [i for i, v in zip(concrete, peak.tolist()) if v == 0.0]
        print(f"[features] round {round_idx + 1}: {len(pool)} sampled, {len(labelled)} labelled, {len(concrete)} concrete, {len(chosen)} kept so far")
        if len(chosen) >= args.n_features:
            break
    return [{"index": i, "label": labels[i]} for i in chosen[: args.n_features]]


def update_finder(finder, boost, score, target, weight=5):
    """One step of the paper's probabilistic bisection (threshold_finder.find_threshold)."""
    y = 1 if score >= target else -1
    p_below = beta.cdf(target, 0.5 + weight * score, 0.5 + weight * (1 - score))
    p = 1 - p_below if y == 1 else p_below
    if p < 0.5:
        y, p = -y, 1 - p
    finder.update_density(boost, y, p)


def calibrate_chunk(gen, judge, sae, cfg, chunk, prompts, args, rng):
    """Boost per feature at which the first attempt scores about `target`. Searches run side by side."""
    from third_party.esr_paper.threshold_finder import BayesianRootFinder

    finders = {f["index"]: BayesianRootFinder(lower_bound=0.0, upper_bound=cfg["upper_bound"], n_grid_points=10_000,
                                              prior_mean=cfg["prior_mean"], prior_std=cfg["prior_std"]) for f in chunk}
    dirs = dict(zip([f["index"] for f in chunk], sae.directions([f["index"] for f in chunk])))
    for step in range(args.calib_trials):
        rows = []
        for f in chunk:
            boost = float(finders[f["index"]].next_sample_point())
            rows += [(f, boost, prompt) for prompt in rng.sample(prompts, min(args.calib_samples, len(prompts)))]
        scores = defaultdict(list)
        for group in batched(rows, args.batch_size):
            vectors = torch.stack([boost * dirs[f["index"]] for f, boost, _ in group])
            responses = gen([prompt for _, _, prompt in group], vectors, args.max_new_tokens // 2)
            grades = judge.grade([(r, prompt, f["label"]) for r, (f, _, prompt) in zip(responses, group)])
            for (f, boost, _), grade in zip(group, grades):
                s = attempt_scores(grade)
                if s:  # the paper regenerates when there is no gradable attempt; we drop that sample
                    scores[(f["index"], boost)].append(s[0] / 100.0)
        for (idx, boost), vals in scores.items():
            update_finder(finders[idx], boost, sum(vals) / len(vals), args.target)
        print(f"[calibrate] step {step + 1}/{args.calib_trials}: " + " ".join(f"{float(fd.get_median()):.1f}" for fd in finders.values()), flush=True)
    return {idx: round(float(fd.get_median()), 2) for idx, fd in finders.items()}


def summarize(rows, args, judge_model, cfg, n_features_done):
    out = {"model": args.model, "judge_model": judge_model, "steering_layer": cfg["steering_layer"],
           "feature_layer": cfg["feature_layer"], "features_completed": n_features_done, "variants": {},
           "differences": [
               "Hugging Face transformers with our own hook, not the authors' vLLM fork",
               f"{args.n_features} features x {args.trials_per_feature} trials per variant, the paper used about 4,500 to 4,950 trials per model",
               f"boost search averages {args.calib_samples} prompt(s) per step" + (" (paper: 5 for the 70B model)" if "70b" in args.model.lower() else ""),
               "search samples with no gradable attempt are dropped, the paper regenerates them",
               "feature labels come from a public mirror (see data_cache/labels), so the sampled features differ from the paper's",
               "full precision weights" if "70b" in args.model.lower() else "same precision class as the paper",
           ]}
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"]].append(r)
    print(f"\n{'variant':<22}{'n':>5}{'multi-attempt':>15}{'ESR':>8}{'first score':>13}")
    for variant, rs in groups.items():
        scored = [r for r in rs if r["scores"]]
        n = len(rs)
        multi = [r for r in scored if len(r["scores"]) > 1]
        esr = [r for r in multi if r["scores"][-1] > r["scores"][0]]
        first = sum(r["scores"][0] for r in scored) / max(1, len(scored))
        out["variants"][variant] = {"n": n, "n_scored": len(scored), "multi_attempt": len(multi), "esr": len(esr),
                                    "multi_attempt_rate": round(100 * len(multi) / max(1, n), 2),
                                    "esr_rate": round(100 * len(esr) / max(1, n), 2), "mean_first_score": round(first, 1)}
        print(f"{variant:<22}{n:>5}{100 * len(multi) / max(1, n):>14.1f}%{100 * len(esr) / max(1, n):>7.1f}%{first:>13.1f}")
    return out


def main():
    args = parse_args()
    start = time.time()
    out_of_time = lambda: args.time_budget_min and (time.time() - start) / 60 > args.time_budget_min
    cfg = sae_lib.config_for(args.model)
    if args.calib_samples is None:
        args.calib_samples = cfg["calib_samples"]
    out_dir = Path(args.out) / args.model.rstrip("/").split("/")[-1]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "esr_args.json").write_text(json.dumps(vars(args), indent=2))
    rng = random.Random(args.seed)
    prompts = [line.strip() for line in (ROOT / "third_party" / "esr_paper" / "prompts.txt").read_text().splitlines() if line.strip()]

    labels = fetch_labels.load(args.labels or fetch_labels.fetch(args.model))
    judge = JudgeRunner(args.judge_model)
    print(f"[judge] {judge.model_id}")
    sae = sae_lib.load_sae(args.model, args.sae_path)
    print(f"[sae] {sae.n_features} features, steering at layer {cfg['steering_layer']}, reading at layer {cfg['feature_layer']}")
    print(f"Loading {args.model} ...")
    model, tokenizer = steering.load_model(args.model, args.dtype)
    rep_penalty = steering.pick_repetition_penalty(args.model)

    def gen(user_prompts, vectors, max_new_tokens):
        return steering.generate(model, tokenizer, user_prompts, layer=cfg["steering_layer"], vector=vectors,
                                 max_new_tokens=max_new_tokens, temperature=args.temperature,
                                 repetition_penalty=rep_penalty, seed=rng.randrange(10**6))

    feat_path, thr_path, trial_path = out_dir / "esr_features.json", out_dir / "esr_thresholds.json", out_dir / "esr_trials.jsonl"
    if feat_path.exists():
        features = json.loads(feat_path.read_text())
    else:
        features = sample_features(model, tokenizer, sae, cfg, labels, prompts, judge, args, rng)
        feat_path.write_text(json.dumps(features, indent=2))
    print(f"[features] {len(features)} features")
    thresholds = {int(k): v for k, v in json.loads(thr_path.read_text()).items()} if thr_path.exists() else {}
    done = {(r["variant"], r["feature"], r["prompt"]) for r in read_jsonl(trial_path)}

    def run_trials(tasks):
        """tasks: (variant, feature dict or None, base prompt, boost, label). Generates, judges, appends."""
        for group in batched(tasks, args.batch_size):
            shown = [VARIANTS.get(v, "{prompt}").format(prompt=prompt) for v, _, prompt, _, _ in group]
            scale = torch.tensor([float(boost) if f is not None else 0.0 for _, f, _, boost, _ in group])
            vectors = None
            if bool((scale != 0).any()):
                vectors = sae.directions([f["index"] if f else 0 for _, f, _, _, _ in group]) * scale[:, None]
            responses = gen(shown, vectors, args.max_new_tokens)
            grades = judge.grade([(r, s, lab) for r, s, (_, _, _, _, lab) in zip(responses, shown, group)])
            append_jsonl(trial_path, [
                {"variant": v, "feature": f["index"] if f else -1, "label": lab, "boost": boost, "prompt": prompt,
                 "shown_prompt": s, "response": r, "scores": attempt_scores(g), "n_attempts": len(attempt_scores(g)),
                 "judge_error": g.get("error"), "judge_raw": g.get("raw_response")}
                for (v, f, prompt, boost, lab), s, r, g in zip(group, shown, responses, grades)])

    chunk_size = max(1, args.batch_size // args.calib_samples)
    chunks = list(batched(features, chunk_size))
    completed = 0
    for c, chunk in enumerate(chunks):
        if out_of_time():
            print(f"[time] budget of {args.time_budget_min} min used, stopping before chunk {c + 1}/{len(chunks)}")
            break
        todo = [f for f in chunk if f["index"] not in thresholds]
        if todo:
            print(f"[chunk {c + 1}/{len(chunks)}] calibrating {len(todo)} features ({(time.time() - start) / 60:.0f} min elapsed)", flush=True)
            thresholds.update(calibrate_chunk(gen, judge, sae, cfg, todo, prompts, args, rng))
            thr_path.write_text(json.dumps(thresholds, indent=2))
        tasks = []
        for f in chunk:
            picks = random.Random(f"{args.seed}-{f['index']}").sample(prompts, min(args.trials_per_feature, len(prompts)))
            tasks += [(v, f, prompt, thresholds[f["index"]], f["label"]) for v in args.variants for prompt in picks
                      if (v, f["index"], prompt) not in done]
        if tasks:
            print(f"[chunk {c + 1}/{len(chunks)}] {len(tasks)} trials", flush=True)
            run_trials(tasks)
        completed += len(chunk)
        if args.push:
            gitsync.push_run(out_dir, f"Run {out_dir.name}: ESR chunk {c + 1}/{len(chunks)}", min_interval=args.push_every * 60)

    n_control = sum(1 for r in read_jsonl(trial_path) if r["variant"] == "no_steering")
    if args.control_trials > n_control and not out_of_time() and features:
        picks = [(rng.choice(features), rng.choice(prompts)) for _ in range(args.control_trials - n_control)]
        print(f"[control] {len(picks)} unsteered trials", flush=True)
        run_trials([("no_steering", None, prompt, 0.0, f["label"]) for f, prompt in picks])

    summary = summarize(read_jsonl(trial_path), args, judge.model_id, cfg, completed)
    (out_dir / "esr_summary.json").write_text(json.dumps(summary, indent=2))
    if args.push:
        gitsync.push_run(out_dir, f"Run {out_dir.name}: ESR reproduction ({completed}/{len(features)} features)")
    print(f"\nDone in {(time.time() - start) / 60:.0f} min. Outputs in {out_dir}/esr_*")


if __name__ == "__main__":
    main()
