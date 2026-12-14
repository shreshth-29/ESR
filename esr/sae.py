"""Goodfire SAEs for Llama, as used by the ESR paper.

The paper steers by adding `value * decoder column` to the residual stream at one layer, and
reads features with relu(encoder(h)) at the SAE's own layer. Both are plain matrix operations,
so the SAE stays on the CPU and we only move the few rows or columns a batch needs.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import torch

# Layers and search ranges copied from the authors' config (vllm-interp llama_models_and_saes.py
# and experiment_01_esr). steering_layer and feature_layer are block indices.
SAE_CONFIGS = {
    "llama-3.3-70b": dict(
        repo="Goodfire/Llama-3.3-70B-Instruct-SAE-l50", file="Llama-3.3-70B-Instruct-SAE-l50.pt",
        steering_layer=33, feature_layer=50,
        prior_mean=7.0, prior_std=5.0, upper_bound=100.0, calib_samples=5,
        label_sources=[("hf", "goodfire/meta-llama/Llama-3.3-70B-Instruct.json"),
                       ("neuronpedia", "llama3.3-70b-it/50-resid-post-gf")],
        detectors="third_party/esr_paper/off_topic_detectors.json",
    ),
    "llama-3.1-8b": dict(
        repo="Goodfire/Llama-3.1-8B-Instruct-SAE-l19", file="Llama-3.1-8B-Instruct-SAE-l19.pth",
        steering_layer=12, feature_layer=19,
        prior_mean=10.0, prior_std=10.0, upper_bound=50.0, calib_samples=1,
        label_sources=[("hf", "goodfire/meta-llama/Llama-3.1-8B-Instruct.json"),
                       ("neuronpedia", "llama3.1-8b-it/19-resid-post-gf")],
        detectors=None,
    ),
}


def config_for(model_name: str) -> dict:
    lower = model_name.lower()
    for key, cfg in SAE_CONFIGS.items():
        if key in lower:
            return {"key": key, **cfg}
    raise SystemExit(f"No SAE config for {model_name}. Supported: {', '.join(SAE_CONFIGS)}")


@dataclass
class SAE:
    w_enc: torch.Tensor  # [F, D]
    b_enc: torch.Tensor  # [F]
    w_dec: torch.Tensor  # [D, F]

    @property
    def n_features(self) -> int:
        return self.w_enc.shape[0]

    def directions(self, feature_ids: List[int]) -> torch.Tensor:
        """Decoder columns for these features, [len(feature_ids), D]."""
        return self.w_dec[:, feature_ids].T.contiguous().float()

    def encode(self, h: torch.Tensor, feature_ids: Optional[List[int]] = None) -> torch.Tensor:
        """relu(W_enc h + b_enc), for all features or only the listed ones. h is [..., D]."""
        w, b = (self.w_enc, self.b_enc) if feature_ids is None else (self.w_enc[feature_ids], self.b_enc[feature_ids])
        return torch.relu(h.float().cpu() @ w.float().T + b.float())


def load_sae(model_name: str, path: Optional[str] = None) -> SAE:
    cfg = config_for(model_name)
    if path is None:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(repo_id=cfg["repo"], filename=cfg["file"])
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    sae = SAE(w_enc=state["encoder_linear.weight"], b_enc=state["encoder_linear.bias"], w_dec=state["decoder_linear.weight"])
    assert sae.w_dec.shape == sae.w_enc.T.shape, (sae.w_dec.shape, sae.w_enc.shape)
    return sae
