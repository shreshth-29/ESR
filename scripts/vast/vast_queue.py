"""Run the whole 70B session as one queue, in one process, so the weights load once.

Order (most important first; every stage resumes and pushes, so a cut-off loses only the tail):
  1. smoke          a 3-feature run of the reproduction into runs_smoke/, to catch setup problems early
  2. reproduction   run_esr.py: the paper's experiment, with and without the meta-prompt, plus a no-steering control
  3. our variant    run_pilot.py (direction + calibration only), then a trimmed run_release.py with probes
  4. replay         run_replay.py
  5. judge + table  judge.py on the refusal runs, make_table.py, final push

    python -m scripts.vast.vast_queue --profile 70b                 # the paid session
    python -m scripts.vast.vast_queue --profile 8b                  # free rehearsal of the same path (Kaggle, two T4s)
    python -m scripts.vast.vast_queue --profile 70b --only table    # rebuild the table

Stage time limits are in minutes and can be changed with the flags below.
"""

import argparse
import importlib
import subprocess
import sys
import time
import traceback
from pathlib import Path

PROFILES = {
    "70b": dict(model="meta-llama/Llama-3.3-70B-Instruct", batch=16, features=120, control=100,
                release_prompts=50, replay_limit=25),
    "8b": dict(model="meta-llama/Llama-3.1-8B-Instruct", batch=8, features=16, control=10,
               release_prompts=10, replay_limit=5),
}


MODULES = {"run_esr": "experiments.run_esr", "run_pilot": "experiments.run_pilot", "run_release": "experiments.run_release",
           "run_replay": "experiments.exploratory.run_replay", "judge": "esr.judge", "make_table": "analysis.make_table"}


def stage(name, module, argv, deadline, always=False):
    """Run module.main() with argv. A failure is reported and the queue moves on."""
    if not always and time.time() > deadline:
        print(f"\n===== SKIP {name}: session time limit reached =====", flush=True)
        return False
    print(f"\n===== START {name} | {time.strftime('%H:%M:%S')} | {module} {' '.join(argv)} =====", flush=True)
    start, old_argv = time.time(), sys.argv
    try:
        sys.argv = [f"{module}.py"] + argv
        importlib.import_module(MODULES[module]).main()
        ok = True
    except SystemExit as e:
        ok = e.code in (None, 0)
        if not ok:
            print(f"{name} exited: {e}")
    except Exception:
        traceback.print_exc()
        ok = False
    finally:
        sys.argv = old_argv
    print(f"===== {'DONE' if ok else 'FAILED'} {name} in {(time.time() - start) / 60:.1f} min =====", flush=True)
    return ok


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--profile", choices=list(PROFILES), required=True)
    p.add_argument("--total-min", type=float, default=265, help="no new GPU stage starts after this")
    p.add_argument("--esr-min", type=float, default=100, help="time for the reproduction")
    p.add_argument("--release-min", type=float, default=70, help="time for our refusal experiment")
    p.add_argument("--only", nargs="*", default=None, choices=["smoke", "esr", "refusal", "replay", "judge", "table"])
    p.add_argument("--no-push", action="store_true")
    args = p.parse_args()
    cfg = PROFILES[args.profile]
    model, batch = cfg["model"], str(cfg["batch"])
    push = [] if args.no_push else ["--push"]
    want = lambda s: args.only is None or s in args.only
    deadline = time.time() + args.total_min * 60
    run_dir = Path("runs") / model.split("/")[-1]
    results = {}

    if want("smoke"):
        results["smoke"] = stage("smoke", "run_esr", ["--model", model, "--smoke", "--out", "runs_smoke"], deadline)
        if not results["smoke"] and args.only is None:
            print("\nThe smoke test failed, so nothing else was started. Fix the error above; stop the machine if it will take long.")
            return
    if want("esr"):
        results["esr"] = stage("reproduction", "run_esr", [
            "--model", model, "--batch-size", batch, "--n-features", str(cfg["features"]), "--calib-samples", "1",
            "--variants", "baseline", "self_monitor", "--control-trials", str(cfg["control"]),
            "--time-budget-min", str(args.esr_min)] + push, deadline)
    if want("refusal"):
        results["direction"] = stage("refusal direction", "run_pilot", ["--model", model, "--batch-size", batch, "--skip-pilot"] + push, deadline)
        if results["direction"]:
            results["release"] = stage("our variant", "run_release", [
                "--model", model, "--batch-size", batch, "--n-prompts", str(cfg["release_prompts"]),
                "--grid", "0.5", "0.75", "1.0", "--release", "0", "--release-strengths", "0.5", "0.75", "1.0",
                "--meta-strengths", "0.75", "1.0", "--probe", "--time-budget-min", str(args.release_min)] + push, deadline)
    if want("replay") and (run_dir / "release.jsonl").exists():
        results["replay"] = stage("replay", "run_replay", ["--model", model, "--batch-size", batch,
                                                            "--limit", str(cfg["replay_limit"])] + push, deadline)
    if want("judge"):
        for source in ("release", "replay"):
            if (run_dir / f"{source}.jsonl").exists():
                results[f"judge {source}"] = stage(f"judge {source}", "judge", ["--runs", str(run_dir), "--source", source, "--workers", "8"] + push, deadline, always=True)
    if want("table"):
        results["table"] = stage("table", "make_table", [], deadline, always=True)
        if not args.no_push:
            from esr import gitsync

            gitsync.push_run(Path("runs"), f"Summary table after {args.profile} session")

    print("\n===== SESSION SUMMARY =====")
    for name, ok in results.items():
        print(f"  {name:<18} {'ok' if ok else 'FAILED or skipped'}")
    out = subprocess.run(["git", "status", "--short", "runs"], capture_output=True, text=True).stdout.strip()
    print("Everything under runs/ is pushed." if not out else f"NOT pushed yet:\n{out}")
    print("If this is a rented machine and the lines above look right, you can destroy it now.")


if __name__ == "__main__":
    main()
