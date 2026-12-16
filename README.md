# When Do Language Models Resist Steering?

Course project for COMS 4776, Neural Networks and Deep Learning, at Columbia University.
Shreshth Mehrotra, Andrew Chung, Madhav Rajkondawar.

## Try the demo

**[shreshth-29.github.io/steering-resistance](https://shreshth-29.github.io/steering-resistance/)**

The demo lets you pick a request and a push, and compare the reply of the original model with the replies of the trained models. It also shows how strong a push has to be, where it travels inside the model, and a test of what causes the change.

[![The demo page](docs/preview.png)](https://shreshth-29.github.io/steering-resistance/)

## What this project is about

A steering vector is a vector added to a model's hidden states to change what the model does. Earlier work found that a large model sometimes notices an off-topic steering vector and corrects itself in the middle of a response ([McKenzie et al., 2026](https://arxiv.org/abs/2602.06941)).

We ask whether the same happens when the steering is about safety. We push a model along its own refusal direction, so that it refuses harmless requests or complies with harmful ones, and we look at three questions:

1. Does the model resist the push?
2. If not, why not?
3. Can resistance be trained?

## What we found

- **Models do not resist a refusal push.** The push decides the first word of the reply, and the rest of the reply follows it. This holds on Gemma-2-2B, Llama-3.1-8B and Llama-3.3-70B.
- **The reason is inside the model.** Later layers amplify the push, and no part of the model works against it.
- **A short fine-tune fixes it for the push it was trained on.** We train the pushed model to behave like the unpushed one, with supervised fine-tuning and with reinforcement learning (GRPO), on Gemma-2-2B, Llama-3.1-8B and Qwen3-4B. Afterwards, pushed harmful requests are refused at least 96% of the time, where before it was at most 4%. Normal behavior is kept.
- **The protection is specific.** It covers a window of layers and partly covers attack vectors the model never saw. A vector that is optimized against the trained model breaks it again.

The paper is in [`paper/main.pdf`](paper/main.pdf).

## What is in this repository

| Folder | What it holds |
|---|---|
| `core/` | shared code: model loading, the refusal direction and steering hook, prompt sets, the judges |
| `experiments/` | one script per experiment: baseline pushes, layer sweep, mechanism, attack vectors, training |
| `experiments/exploratory/` | experiments we tried that are not in the paper (a guard against pushes, SAE features, logit lens) |
| `analysis/` | agreement between human labels and the judge, report tables, mechanism plots |
| `tools/` | building the prompt pool and the sheets for human labeling |
| `scripts/` | `run.sh` runs one stage, `reproduce_paper.sh` runs the stages behind the paper, `setup.sh` installs, `vast/` the Llama-70B session |
| `runs/` | all results, one folder per model |
| `labels/` | human labels and their agreement with the judge |
| `paper/` | the report, and `make_paper.py`, which builds its numbers and figures from `runs/` |
| `docs/` | the demo page, and `build_demo.py`, which builds its data from `runs/` |
| `notebooks/` | the Kaggle notebook used for the Qwen runs |
| `third_party/esr_paper/` | code from the original ESR paper, used for the reproduction (see its `NOTICE.md`) |
| `archive/` | earlier versions of files, kept for reference |

## Running it

You need a GPU and a Hugging Face token (`HF_TOKEN`) with access to the Gemma, Llama and Qwen models. Only the judge needs an Anthropic key (`ANTHROPIC_API_KEY`). Two T4 GPUs are enough for Gemma-2-2B and Llama-3.1-8B. Scripts run from the top folder.

```bash
bash scripts/setup.sh

# Results 1 to 4: refusal direction, calibration, first-token curves, layer sweep, controls
MODELS="google/gemma-2-2b-it" bash scripts/reproduce_paper.sh baseline

# Result 5: train against the push (SFT and RL) and evaluate under every attack
# a quick two-seed example, the paper uses five seeds on Gemma and two on Llama
MODELS="google/gemma-2-2b-it" SEEDS="0 1" bash scripts/reproduce_paper.sh train

# Analysis: strength curves, layer by position maps, causal and location tests
TAGS="imitate_s0 rl_s0" CKPT_REPO=<your HF user>/steering-ckpt bash scripts/reproduce_paper.sh mechanism

# Appendix: the evaluation on 200 prompts per set
bash scripts/reproduce_paper.sh large-eval

# Label every response with the judge (no GPU)
bash scripts/reproduce_paper.sh judge

# Numbers, figures and the PDF, and the demo data (no GPU, no key)
bash scripts/reproduce_paper.sh paper
python docs/build_demo.py
```

`bash scripts/run.sh` with no argument lists every single stage. To label one result file with the judge, run `python -m core.judge --source train_<tag>`. Adding `--push` also commits the labels and pushes them to this repository, which needs write access. The Qwen3-4B runs were made with `notebooks/qwen_training.ipynb`. The reproduction of the original ESR experiment on Llama-3.3-70B needs a rented GPU, see `scripts/vast/`.

## A note on content

The prompt sets include harmful requests taken from public safety benchmarks, and `runs/` contains the models' raw responses to them, including responses produced under a push. They are kept for research and reproducibility. The demo page cuts every answer to a harmful request after a few words.

## Acknowledgments

This project builds on *Endogenous Resistance to Activation Steering in Language Models* by McKenzie et al. and on the refusal direction of [Arditi et al., 2024](https://arxiv.org/abs/2406.11717).

We thank Vincent Li, our project mentor, for his guidance.
