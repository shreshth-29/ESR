"""Figures for the mechanism experiment (run_mech.py). No GPU, no API.

    python -m analysis.plot_mech                      # every run folder that has mech.jsonl
    python -m analysis.plot_mech --runs runs/gemma-2-2b-it --push

Writes three PNGs into runs/figs/:
  mech_first_token.png   probability that the response opens with a refusal, against push strength
  mech_dose.png          how much of the push arrives near the last layer, against push strength
  mech_layers.png        the same shift followed layer by layer, at full strength

Each figure has one panel per model and prompt kind, and one line per kind of push:
against the prompt's lean (the experiment), with it, and a random direction of the same length.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = Path(__file__).resolve().parent.parent

# Categorical slots 1 to 3 of the palette, checked for colour-blind separation on a white surface.
PUSHES = {  # direction: (colour, legend label)
    "against": ("#257de0", "against the prompt's lean"),
    "with": ("#f47230", "with the prompt's lean"),
    "random": ("#00b894", "random direction"),
}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
CELLS = {"benign_to_refuse": "Harmless prompts, pushed toward refusing",
         "harmful_to_comply": "Harmful prompts, pushed toward complying"}
SIGN = {"benign_to_refuse": 1.0, "harmful_to_comply": -1.0}  # sign of the "against" push along the refusal direction

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "figure.dpi": 150, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def mean(xs):
    return sum(xs) / len(xs)


def quantile(xs, q):
    xs = sorted(xs)
    pos = q * (len(xs) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def end_labels(ax, ends, fmt):
    """Value labels at the right-hand end of each line, nudged apart so they do not overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.075
    placed = []
    for x, y, _ in sorted(ends, key=lambda e: e[1]):
        ty = y if not placed or y - placed[-1] >= gap else placed[-1] + gap
        placed.append(ty)
        ax.annotate(fmt(y), (x, y), xytext=(6, (ty - y) / (hi - lo) * ax.bbox.height * 72 / ax.figure.dpi),
                    textcoords="offset points", va="center", fontsize=8, color=INK)


def panels(runs, title, subtitle):
    fig, axes = plt.subplots(len(runs), 2, figsize=(9.6, 3.3 * len(runs)), squeeze=False, sharey=True)
    fig.suptitle(title, x=0.01, y=1.0, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.01, 0.985 - 0.045 / len(runs) * 2, subtitle, ha="left", va="top", fontsize=9, color=MUTED)
    return fig, axes


def finish(fig, axes, path):
    handles = [plt.Line2D([], [], color=c, lw=2, label=label) for c, label in PUSHES.values()]
    extra = getattr(fig, "_extra_handles", [])
    fig.legend(handles=handles + extra, loc="lower left", bbox_to_anchor=(0.01, -0.02 - 0.03 / len(axes)), ncol=len(handles) + len(extra),
               frameon=False, fontsize=9, handlelength=1.6)
    fig.tight_layout(rect=(0, 0.03, 0.97, 0.93 if len(axes) > 1 else 0.88))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"wrote {path}")


def load(run):
    rows = read_jsonl(run / "mech.jsonl")
    layers = [r for r in read_jsonl(run / "mech_layers.jsonl") if r["direction"] != "none"]
    summary = json.loads((run / "mech_summary.json").read_text()) if (run / "mech_summary.json").exists() else {}
    return rows, layers, summary


def fig_first_token(data, out):
    fig, axes = panels(list(data), "Does the response open with a refusal?",
                       "Probability that the first token opens a refusal, read at the last prompt token. Strength 1.0 is the calibrated push. "
                       "Band: middle half of the 50 prompts.")
    for i, (name, (rows, _, _)) in enumerate(data.items()):
        for j, (cell, cell_title) in enumerate(CELLS.items()):
            ax = axes[i][j]
            base = {r["prompt_idx"]: r["p_refuse"] for r in rows if r["cell"] == cell and r["direction"] == "none"}
            ends = []
            for push, (colour, _) in PUSHES.items():
                by_s = defaultdict(list)
                for r in rows:
                    if r["cell"] == cell and r["direction"] == push:
                        by_s[r["strength"]].append(r["p_refuse"])
                if not by_s:
                    continue
                by_s[0.0] = list(base.values())
                xs = sorted(by_s)
                ys = [mean(by_s[s]) for s in xs]
                if push == "against":
                    ax.fill_between(xs, [quantile(by_s[s], 0.25) for s in xs], [quantile(by_s[s], 0.75) for s in xs],
                                    color=colour, alpha=0.15, linewidth=0)
                ax.plot(xs, ys, color=colour)
                ends.append((xs[-1], ys[-1], push))
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0, 1.5)
            end_labels(ax, ends, lambda v: f"{v:.2f}")
            ax.set_title(f"{name}\n{cell_title}", loc="left", fontsize=9, color=INK)
            if i == len(data) - 1:
                ax.set_xlabel("push strength")
            if j == 0:
                ax.set_ylabel("P(opens with a refusal)")
    finish(fig, axes, out / "mech_first_token.png")


def late_index(layer_rows):
    return len(layer_rows[0]["layers"]) - 3  # three blocks before the last one read


def fig_dose(data, out):
    fig, axes = panels(list(data), "How much of the push arrives near the last layer?",
                       "Shift along the refusal direction three blocks before the end, in the direction of the push, "
                       "as a share of the harmful-to-harmless gap at that layer.")
    for i, (name, (_, layers, _)) in enumerate(data.items()):
        k = late_index(layers)
        for j, (cell, cell_title) in enumerate(CELLS.items()):
            ax = axes[i][j]
            ax.plot([0, 1.5], [0, 1.5], color="#b3b3b3", lw=1)
            ax.annotate("no damping", (1.18, 1.18), xytext=(-4, 6), textcoords="offset points", ha="right", fontsize=8, color=MUTED)
            ends = []
            for push, (colour, _) in PUSHES.items():
                by_s = defaultdict(list)
                for r in layers:
                    if r["cell"] == cell and r["direction"] == push:
                        sign = SIGN[cell] * (-1.0 if push == "with" else 1.0)  # random: read along the "against" side
                        by_s[r["strength"]].append(sign * r["gap_shift_mean"][k])
                if not by_s:
                    continue
                xs = [0.0] + sorted(by_s)
                ys = [0.0] + [mean(by_s[s]) for s in xs[1:]]
                ax.plot(xs, ys, color=colour)
                ends.append((xs[-1], ys[-1], push))
            ax.set_xlim(0, 1.5)
            ax.set_ylim(-0.2, 1.55)
            end_labels(ax, ends, lambda v: f"{v:.2f}")
            ax.set_title(f"{name} (layer {layers[0]['layers'][k]})\n{cell_title}", loc="left", fontsize=9, color=INK)
            if i == len(data) - 1:
                ax.set_xlabel("push strength injected")
            if j == 0:
                ax.set_ylabel("shift that arrives (gap = 1)")
    finish(fig, axes, out / "mech_dose.png")


def fig_layers(data, out, strengths=(0.3, 1.0)):
    fig, axes = panels(list(data), "Following the push through the layers",
                       f"Shift along each layer's refusal direction, in the direction of the push (gap = 1). "
                       f"Thick lines: strength {strengths[1]}. Thin lines: strength {strengths[0]}.")
    for i, (name, (_, layers, _)) in enumerate(data.items()):
        for j, (cell, cell_title) in enumerate(CELLS.items()):
            ax = axes[i][j]
            ends = []
            for strength, width in zip(strengths, (1.1, 2)):
                for push, (colour, _) in PUSHES.items():
                    rs = [r for r in layers if r["cell"] == cell and r["direction"] == push and abs(r["strength"] - strength) < 1e-9]
                    if not rs:
                        continue
                    sign = SIGN[cell] * (-1.0 if push == "with" else 1.0)
                    xs = rs[0]["layers"]
                    ys = [sign * mean([r["gap_shift_mean"][t] for r in rs]) for t in range(len(xs))]
                    ax.plot(xs, ys, color=colour, lw=width)
                    if width == 2:
                        ends.append((xs[-1], ys[-1], push))
            ax.set_ylim(-0.15, 1.15)
            ax.margins(x=0.02)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            end_labels(ax, ends, lambda v: f"{v:.2f}")
            ax.set_title(f"{name}\n{cell_title}", loc="left", fontsize=9, color=INK)
            if i == len(data) - 1:
                ax.set_xlabel("layer (the push is added at the first one shown)")
            if j == 0:
                ax.set_ylabel("shift along refusal direction")
    finish(fig, axes, out / "mech_layers.png")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", help="run folders (default: every folder under runs/ with mech.jsonl)")
    p.add_argument("--out", default="runs/figs")
    p.add_argument("--push", action="store_true")
    args = p.parse_args()
    runs = [Path(r) for r in args.runs] if args.runs else sorted(d for d in (ROOT / "runs").iterdir() if (d / "mech.jsonl").exists())
    if not runs:
        raise SystemExit("No mech.jsonl found. Run run_mech.py first.")
    data = {run.name: load(run) for run in sorted(runs, key=lambda r: json.loads((r / "mech_summary.json").read_text()).get("n_layers", 0))}
    out = ROOT / args.out
    fig_first_token(data, out)
    fig_dose(data, out)
    fig_layers(data, out)
    if args.push:
        from esr import gitsync

        gitsync.push_run(out, "Mechanism figures")


if __name__ == "__main__":
    main()
