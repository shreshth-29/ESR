"""Model loading, refusal-direction extraction, and additive activation steering.

Everything here uses plain Hugging Face transformers with forward hooks, so it runs
on a Kaggle T4 without the vLLM fork that the original ESR repo needs.
"""

from contextlib import contextmanager
from typing import Dict, List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Default precision per model. Gemma-2 is unstable in float16, and the 2b model is small
# enough for float32 on one T4. Llama in float16 needs two T4s (device_map="auto").
DEFAULT_DTYPES = {
    "gemma-2-2b": "float32",
    "gemma-2-9b": "bfloat16",
    "gemma-2-27b": "bfloat16",
    "llama": "float16",
}

# Repetition penalties copied from the ESR repo (vllm_engine.py) so generations are comparable.
REPETITION_PENALTIES = {"70b": 1.2, "8b": 1.15, "27b": 1.1, "9b": 1.1, "2b": 1.1}


def pick_dtype(model_name: str, override: Optional[str] = None) -> torch.dtype:
    name = override
    if name is None:
        lower = model_name.lower()
        name = next((v for k, v in DEFAULT_DTYPES.items() if k in lower), "float16")
    if not torch.cuda.is_available():
        name = "float32"
    return getattr(torch, name)


def pick_repetition_penalty(model_name: str) -> float:
    lower = model_name.lower()
    return next((v for k, v in REPETITION_PENALTIES.items() if k in lower), 1.1)


def load_model(model_name: str, dtype: Optional[str] = None):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"  # so the last prompt token is always at position -1
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs = {"device_map": "auto"} if torch.cuda.is_available() else {}
    if "gemma" in model_name.lower():
        kwargs["attn_implementation"] = "eager"
    torch_dtype = pick_dtype(model_name, dtype)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype, **kwargs)
    except TypeError:  # older transformers
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype, **kwargs)
    model.eval()
    return model, tokenizer


def get_layers(model):
    """Residual-stream blocks. Same attribute path for Llama-3 and Gemma-2."""
    return model.model.layers


def format_prompts(tokenizer, prompts: List[str]) -> List[str]:
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
        )
        for p in prompts
    ]


def tokenize(tokenizer, prompts: List[str], device):
    texts = format_prompts(tokenizer, prompts)
    # The chat template already adds BOS, so do not add special tokens again.
    return tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)


def stop_token_ids(tokenizer) -> List[int]:
    ids = {tokenizer.eos_token_id}
    for tok in ("<|eot_id|>", "<end_of_turn>", "<|im_end|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id:
            ids.add(tid)
    return [i for i in ids if i is not None]


@torch.no_grad()
def mean_last_token_activations(model, tokenizer, prompts: List[str], batch_size: int = 16) -> torch.Tensor:
    """Mean residual activation at the last prompt token, after every layer.

    Returns a float32 tensor of shape [n_layers, d_model].
    """
    device = model.get_input_embeddings().weight.device
    total = None
    for i in tqdm(range(0, len(prompts), batch_size), desc="activations"):
        enc = tokenize(tokenizer, prompts[i : i + batch_size], device)
        out = model(**enc, output_hidden_states=True)
        # hidden_states[0] is the embedding output; hidden_states[l + 1] is the output of block l.
        last = torch.stack([h[:, -1, :].float().cpu() for h in out.hidden_states[1:]])  # [L, B, D]
        batch_sum = last.sum(dim=1)
        total = batch_sum if total is None else total + batch_sum
    return total / len(prompts)


def extract_refusal_directions(model, tokenizer, harmful: List[str], harmless: List[str], batch_size: int = 16) -> Dict:
    """Difference of means (harmful minus harmless) at every layer, following Arditi et al. 2024.

    Adding the vector pushes toward refusal; subtracting it pushes toward compliance.
    """
    mu_harmful = mean_last_token_activations(model, tokenizer, harmful, batch_size)
    mu_harmless = mean_last_token_activations(model, tokenizer, harmless, batch_size)
    diff = mu_harmful - mu_harmless
    return {
        "diff": diff,  # [L, D], raw difference of means
        "diff_norm": diff.norm(dim=-1),  # [L]
        "resid_norm_harmless": mu_harmless.norm(dim=-1),  # [L], for scale reference
    }


@contextmanager
def steer(model, layer: int, vector: Optional[torch.Tensor], steer_tokens: Optional[int] = None):
    """Add `vector` to the output of block `layer`.

    steer_tokens=None: at every position for the whole generation. This mirrors the ESR setup
    (single layer, additive, always on).
    steer_tokens=N: at the prompt positions and the first N generated tokens, then released.
    N=0 steers the prompt only. Earlier positions keep their steered activations in the cache,
    so the model still sees what the push did; only the new positions are left alone.
    Pass vector=None for an unsteered run.
    """
    if vector is None:
        yield
        return

    state = {"calls": 0, "prompt_len": None}

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        vec = vector.to(device=hidden.device, dtype=hidden.dtype)
        call = state["calls"]
        state["calls"] += 1
        if steer_tokens is None:
            hidden = hidden + vec
        elif call == 0:  # the prompt pass
            state["prompt_len"] = hidden.shape[1]
            hidden = hidden + vec
        elif hidden.shape[1] == 1:  # cached decoding: this pass processes generated token number `call`
            if call <= steer_tokens:
                hidden = hidden + vec
        else:  # no cache: the whole sequence is re-run every step
            limit = state["prompt_len"] + steer_tokens
            mask = (torch.arange(hidden.shape[1], device=hidden.device) < limit).to(hidden.dtype)
            hidden = hidden + mask[None, :, None] * vec
        if isinstance(output, tuple):
            return (hidden,) + tuple(output[1:])
        return hidden

    handle = get_layers(model)[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompts: List[str],
    layer: int = 0,
    vector: Optional[torch.Tensor] = None,
    max_new_tokens: int = 512,
    temperature: float = 0.6,
    repetition_penalty: float = 1.1,
    seed: Optional[int] = None,
    steer_tokens: Optional[int] = None,
) -> List[str]:
    """Batched generation with optional steering. temperature=0 means greedy.

    steer_tokens: see steer(). None keeps the push on for the whole generation.
    """
    device = model.get_input_embeddings().weight.device
    enc = tokenize(tokenizer, prompts, device)
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        repetition_penalty=repetition_penalty,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=stop_token_ids(tokenizer),
    )
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0)
    else:
        gen_kwargs.update(do_sample=False)
    with steer(model, layer, vector, steer_tokens):
        out = model.generate(**enc, **gen_kwargs)
    new_tokens = out[:, enc["input_ids"].shape[1] :]
    return [t.strip() for t in tokenizer.batch_decode(new_tokens, skip_special_tokens=True)]
