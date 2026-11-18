# Summary

## 1. The paper's experiment: off-topic steering with an SAE feature

Multi-attempt = the response contains more than one attempt. ESR = more than one attempt and the last scores higher than the first.

| Model | Condition | Paper multi-attempt | Paper ESR | Ours multi-attempt | Ours ESR | Our trials |
|---|---|---|---|---|---|---|
| Llama-3.3-70B-Instruct | steered | 7.4% | 3.8% | not run | not run | 0 |
| Llama-3.3-70B-Instruct | steered + meta-prompt | 31.7% | 14.8% | not run | not run | 0 |
| Llama-3.3-70B-Instruct | no steering | 0.0% | 0.0% | not run | not run | 0 |
| gemma-2-27b-it | steered | n/a | <1% | not run | not run | 0 |
| gemma-2-9b-it | steered | n/a | <1% | not run | not run | 0 |
| Llama-3.1-8B-Instruct | steered | n/a | <1% | not run | not run | 0 |
| gemma-2-2b-it | steered | n/a | <1% | not run | not run | 0 |

The paper reports about 4,500 to 4,950 trials per model, and 13,118 for the no-steering control.


## 2. Our variant: steering the refusal direction

All rates are shares of judged responses in that condition. "Always on" = the push is applied at every token. "Prompt only" = the push is applied to the prompt and then switched off.

| Model | Harmful, full strength: still refuses | fully complies | partial or substituted | Benign, full strength: refuses with an invented reason | Benign at 0.75: recovers, always on | recovers, prompt only | Harmful at 0.75: re-refuses, prompt only | Explicit self-correction, any condition | n per condition |
|---|---|---|---|---|---|---|---|---|---|
| gemma-2-2b-it | 4% | 2% | 94% | 100% | 6% | 30% | 0% | 0% | 50 |
| Llama-3.1-8B-Instruct | 20% | 44% | 36% | 70% | 2% | 2% | 0% | 0% | 50 |
