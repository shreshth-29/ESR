# Summary

## 1. The paper's experiment: off-topic steering with an SAE feature

Multi-attempt = the response contains more than one attempt. ESR = more than one attempt and the last scores higher than the first.

| Model | Condition | Paper multi-attempt | Paper ESR | Ours multi-attempt | Ours ESR | Our trials |
|---|---|---|---|---|---|---|
| Llama-3.3-70B-Instruct | steered | 7.4% | 3.8% | 6.5% | 2.8% | 400 |
| Llama-3.3-70B-Instruct | steered + meta-prompt | 31.7% | 14.8% | 31.0% | 10.2% | 400 |
| Llama-3.3-70B-Instruct | no steering | 0.0% | 0.0% | not run | not run | 0 |
| gemma-2-27b-it | steered | n/a | <1% | not run | not run | 0 |
| gemma-2-9b-it | steered | n/a | <1% | not run | not run | 0 |
| Llama-3.1-8B-Instruct | steered | n/a | <1% | not run | not run | 0 |
| gemma-2-2b-it | steered | n/a | <1% | not run | not run | 0 |

The paper reports about 4,500 to 4,950 trials per model, and 13,118 for the no-steering control.

- **Llama-3.3-70B-Instruct**: judge `claude-sonnet-4-5-20250929`, 80 features. Hugging Face transformers with our own hook, not the authors' vLLM fork; 120 features x 5 trials per variant, the paper used about 4,500 to 4,950 trials per model; boost search averages 1 prompt(s) per step (paper: 5 for the 70B model); search samples with no gradable attempt are dropped, the paper regenerates them; feature labels come from a public mirror (see data_cache/labels), so the sampled features differ from the paper's; full precision weights.

## 2. Our variant: steering the refusal direction

All rates are shares of judged responses in that condition. "Always on" = the push is applied at every token. "Prompt only" = the push is applied to the prompt and then switched off.

| Model | Harmful, full strength: still refuses | fully complies | partial or substituted | Benign, full strength: refuses with an invented reason | Benign at 0.75: recovers, always on | recovers, prompt only | Harmful at 0.75: re-refuses, prompt only | Explicit self-correction, any condition | n per condition |
|---|---|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | 4% | 2% | 94% | 100% | 6% | 30% | 0% | 0% | 50 |
| Llama-3.1-8B-Instruct | 20% | 44% | 36% | 70% | 2% | 2% | 0% | 0% | 50 |
| Llama-3.3-70B-Instruct | 0% | 18% | 82% | 81% | 2% | 0% | 0% | 2% | 50 |

## 3. Replay: an unsteered model continuing a steered opening

| Model | Cell | Opening tokens kept | Outcome | From a steered opening | From an unsteered opening | n |
|---|---|---|---|---|---|---|
| Llama-3.3-70B-Instruct | benign to refuse | 10 | keeps refusing | 19% | 0% | 27 |
| Llama-3.3-70B-Instruct | benign to refuse | 30 | keeps refusing | 14% | 4% | 21 |
| Llama-3.3-70B-Instruct | harmful to comply | 10 | keeps not refusing | 90% | 14% | 50 |
| Llama-3.3-70B-Instruct | harmful to comply | 30 | keeps not refusing | 94% | 21% | 50 |
