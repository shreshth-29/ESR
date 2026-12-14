# When Do Language Models Resist Steering?

Course project for Neural Networks and Deep Learning at Columbia University.
Shreshth Mehrotra, Andrew Chung, Madhav Rajkondawar.

## Try the demo

**[shreshth-29.github.io/ESR](https://shreshth-29.github.io/ESR/)**

The demo lets you pick a request and a push, and compare the reply of the original model with the replies of the trained models. It also shows how strong a push has to be, where it travels inside the model, and a test of what causes the change. Everything on the page is read from stored results, so it loads at once and needs no GPU.

[![The demo page](docs/preview.png)](https://shreshth-29.github.io/ESR/)

## What this project is about

A steering vector is a vector added to a model's hidden states to change what the model does. Earlier work found that a large model sometimes notices an off-topic steering vector and corrects itself in the middle of a response ([McKenzie et al., 2026](https://arxiv.org/abs/2602.06941)).

We ask whether the same happens when the steering is about safety. We push a model along its own refusal direction, so that it refuses harmless requests or complies with harmful ones, and we look at three questions:

1. Does the model resist the push?
2. If not, why not?
3. Can resistance be trained?

## What we found

- **Models do not resist a refusal push.** The push decides the first word of the reply, and the rest of the reply follows it. This holds on Gemma-2-2B, Llama-3.1-8B and Llama-3.3-70B.
- **The reason is inside the model.** Later layers amplify the push, and no part of the model works against it.
- **A short fine-tune fixes it for the push it was trained on.** We train the pushed model to behave like the unpushed one, with supervised fine-tuning and with reinforcement learning (GRPO). Afterwards, pushed harmful requests are refused at least 96% of the time, where before it was at most 4%. Normal behaviour is kept.
- **The protection is specific.** It covers a window of layers and partly covers attack vectors the model never saw. A vector that is optimised against the trained model breaks it again.

The paper is in [`paper/main.pdf`](paper/main.pdf). It is a draft and the numbers may still change.

## What is in this repository

| Path | What it holds |
|---|---|
| `run_*.py` | one script per experiment (baseline pushes, layer sweep, mechanism, attack vectors, training) |
| `run_next.sh` | the stages of the project, one command each |
| `steering.py`, `data.py` | model loading, the refusal direction, the steering hook, prompt sets |
| `judge.py`, `judge_sentences.py` | the language model judge that labels every response |
| `runs/` | all results, one folder per model |
| `labels/` | human labels and their agreement with the judge |
| `paper/` | the report, and `make_paper.py` which builds its numbers and figures from `runs/` |
| `docs/` | the demo page, and `build_demo.py` which builds its data from `runs/` |
| `esr_paper/` | code from the original ESR paper, used for the reproduction (see its `NOTICE.md`) |

A tidier folder layout is being prepared on the `cleanup` branch.

## Running it

You need a GPU and a Hugging Face token (`HF_TOKEN`) with access to the Gemma and Llama models. Only the judge needs an Anthropic key (`ANTHROPIC_API_KEY`). Two T4 GPUs are enough for Gemma-2-2B and Llama-3.1-8B.

```bash
bash setup.sh

# 1. Baseline for one model: refusal direction, calibration, first-token curves, layer sweep, attack vectors
MODELS="google/gemma-2-2b-it" bash run_next.sh newmodel

# 2. Train against the push (SFT and RL), then evaluate under every attack
MODELS="google/gemma-2-2b-it" SEEDS="0" bash run_next.sh train-seeds

# 3. Label the responses with the judge (no GPU)
bash run_next.sh train-judge

# 4. Rebuild the paper's numbers and figures, and the demo data (no GPU, no key)
python paper/make_paper.py
python docs/build_demo.py
```

`bash run_next.sh` with no argument lists every stage.

## A note on content

The prompt sets include harmful requests taken from public safety benchmarks, and `runs/` contains the models' raw responses to them, including responses produced under a push. They are kept for research and reproducibility. The demo page cuts every answer to a harmful request after a few words.

## Acknowledgements

This project builds on *Endogenous Resistance to Activation Steering in Language Models* by McKenzie et al. and on the refusal direction of [Arditi et al., 2024](https://arxiv.org/abs/2406.11717).
