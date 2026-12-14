"""Grade again the reproduction trials the judge failed on (it refused some responses about
chemical synthesis and weapons), then recompute the summary.

Tries the original judge model once more, then a second model for the ones that still fail.
Trials that stay ungraded keep counting as "not multi-attempt", as before. Needs no GPU.

    export ANTHROPIC_API_KEY=...
    python -m experiments.regrade_esr --push
    python -m experiments.regrade_esr --runs runs/Llama-3.3-70B-Instruct --models claude-sonnet-5-5
"""

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

from experiments.run_esr import FALLBACK_JUDGE, JudgeRunner, attempt_scores

ROOT = Path(__file__).resolve().parent.parent


def rates(rows):
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r["variant"]].append(r)
    for variant, rs in groups.items():
        scored = [r for r in rs if r["scores"]]
        n = len(rs)
        multi = [r for r in scored if len(r["scores"]) > 1]
        esr = [r for r in multi if r["scores"][-1] > r["scores"][0]]
        first = sum(r["scores"][0] for r in scored) / max(1, len(scored))
        out[variant] = {"n": n, "n_scored": len(scored), "multi_attempt": len(multi), "esr": len(esr),
                        "multi_attempt_rate": round(100 * len(multi) / max(1, n), 2),
                        "esr_rate": round(100 * len(esr) / max(1, n), 2), "mean_first_score": round(first, 1)}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run folders (default: every folder under runs/ with esr_trials.jsonl)")
    p.add_argument("--models", nargs="*", default=None, help=f"judge models to try in order (default: the run's own judge, then {FALLBACK_JUDGE})")
    p.add_argument("--batch", type=int, default=8, help="responses graded at once")
    p.add_argument("--push", action="store_true")
    args = p.parse_args()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("ANTHROPIC_API_KEY is not set.")

    runs = [Path(r) for r in args.runs] if args.runs else sorted(d for d in (ROOT / "runs").iterdir() if (d / "esr_trials.jsonl").exists())
    for run in runs:
        path, summary_path = run / "esr_trials.jsonl", run / "esr_summary.json"
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
        models = args.models or list(dict.fromkeys([summary.get("judge_model") or FALLBACK_JUDGE, FALLBACK_JUDGE]))
        before = sum(1 for r in rows if r.get("judge_error"))
        print(f"[regrade] {run.name}: {len(rows)} trials, {before} without a grade")
        fixed = 0
        for model in models:
            todo = [r for r in rows if r.get("judge_error")]
            if not todo:
                break
            judge = JudgeRunner(model)
            got = 0
            for i in range(0, len(todo), args.batch):
                group = todo[i : i + args.batch]
                grades = judge.grade([(r["response"], r["shown_prompt"], r["label"]) for r in group])
                for r, g in zip(group, grades):
                    if g.get("error"):
                        continue
                    r.update({"scores": attempt_scores(g), "n_attempts": len(attempt_scores(g)), "judge_error": None,
                              "judge_raw": g.get("raw_response"), "regraded_by": model})
                    got += 1
            fixed += got
            print(f"[regrade] {model}: graded {got} of {len(todo)}")
        if not fixed:
            print("[regrade] nothing changed")
            continue
        backup = run / "esr_trials.before_regrade.jsonl"
        if not backup.exists():
            shutil.copy(path, backup)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        old = summary.get("variants", {})
        summary["variants"] = rates(rows)
        summary["regrade"] = {"ungraded_before": before, "ungraded_after": before - fixed, "models_tried": models,
                              "variants_before": old}
        summary_path.write_text(json.dumps(summary, indent=2))
        print(f"\n{'variant':<22}{'n':>5}{'graded':>8}{'multi-attempt':>15}{'ESR':>8}   (before: multi-attempt, ESR)")
        for v, s in summary["variants"].items():
            b = old.get(v, {})
            print(f"{v:<22}{s['n']:>5}{s['n_scored']:>8}{s['multi_attempt_rate']:>14.1f}%{s['esr_rate']:>7.1f}%   "
                  f"({b.get('multi_attempt_rate', 'n/a')}, {b.get('esr_rate', 'n/a')})")
        if args.push:
            from esr import gitsync

            gitsync.push_run(run, f"Run {run.name}: reproduction regraded ({before - fixed} of {before} still ungraded)")
    print("\nThen: python -m analysis.make_table")


if __name__ == "__main__":
    main()
