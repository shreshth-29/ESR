# Code from the ESR paper

The files in this folder come from https://github.com/agencyenterprise/endogenous-steering-resistance
(commit 4e97af9, AE Studio, Apache License 2.0, see LICENSE), the code for
"Endogenous Resistance to Activation Steering in Language Models" (McKenzie et al.).

| File | Status |
|---|---|
| judge.py | Copied. One line changed: the Claude reply is read from its text blocks, not from block 0 |
| threshold_finder.py | Copied unchanged |
| concreteness_filtering.py | Copied. Same one-line change as judge.py |
| utils.py | Copied unchanged |
| prompts.txt | Copied unchanged (the 37 prompts) |
| off_topic_detectors.json | Copied unchanged (Llama-3.3-70B detector features) |

Everything else in this repository is our own. `run_esr.py` re-implements the paper's
Experiment 1 loop on top of Hugging Face transformers; it does not use the authors' vLLM fork.
