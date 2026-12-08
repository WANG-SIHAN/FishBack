from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import torch


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    d: int
    d_k: int
    d_v: int
    vocab_size: int


CONFIGS: Dict[str, ExperimentConfig] = {
    "tiny": ExperimentConfig("tiny", d=4, d_k=4, d_v=4, vocab_size=10),
    "small": ExperimentConfig("small", d=8, d_k=8, d_v=8, vocab_size=50),
    "medium": ExperimentConfig("medium", d=16, d_k=16, d_v=16, vocab_size=100),
}


@dataclass
class ToyParams:
    W_Q: torch.Tensor
    W_K: torch.Tensor
    W_V: torch.Tensor
    W_O: torch.Tensor
    W_U: torch.Tensor
    d_k: int

    def as_tuple(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        return self.W_Q, self.W_K, self.W_V, self.W_O, self.W_U, self.d_k


def require_cuda(device: torch.device) -> None:
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    if device.type != "cuda":
        raise RuntimeError("Experiment 0 is configured to require GPU execution; pass a CUDA device.")


def _kaiming_matrix(shape: Tuple[int, int], *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    matrix = torch.empty(shape, device=device, dtype=dtype)
    torch.nn.init.kaiming_normal_(matrix, mode="fan_in", nonlinearity="linear")
    return matrix


def initialize_params(
    config: ExperimentConfig,
    *,
    seed: int = 42,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> ToyParams:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    return ToyParams(
        W_Q=_kaiming_matrix((config.d_k, config.d), device=device, dtype=dtype),
        W_K=_kaiming_matrix((config.d_k, config.d), device=device, dtype=dtype),
        W_V=_kaiming_matrix((config.d_v, config.d), device=device, dtype=dtype),
        W_O=_kaiming_matrix((config.d, config.d_v), device=device, dtype=dtype),
        W_U=_kaiming_matrix((config.vocab_size, config.d), device=device, dtype=dtype),
        d_k=config.d_k,
    )


def generate_data(
    config: ExperimentConfig,
    *,
    n_contexts: int = 5,
    n_base_points: int = 20,
    n_probes: int = 3,
    seed: int = 42,
    device: torch.device,
    dtype: torch.dtype = torch.float64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed + 17)
    contexts = torch.randn((n_contexts, config.d), generator=generator, device=device, dtype=dtype)
    base_points = torch.randn(
        (n_contexts, n_base_points, config.d),
        generator=generator,
        device=device,
        dtype=dtype,
    )
    probes = torch.randn((n_probes, config.vocab_size), generator=generator, device=device, dtype=dtype)
    probes = probes / torch.linalg.norm(probes, dim=1, keepdim=True).clamp_min(1e-30)
    return contexts, base_points, probes


def forward(h: torch.Tensor, c: torch.Tensor, params: ToyParams):
    q_attn = params.W_Q @ h
    k_c = params.W_K @ c
    score = (q_attn @ k_c) / (params.d_k**0.5)
    a = torch.sigmoid(score)
    v_h = params.W_V @ h
    v_c = params.W_V @ c
    attn_out = params.W_O @ ((1.0 - a) * v_h + a * v_c)
    z = h + attn_out
    lambda_out = params.W_U @ z
    return lambda_out, z, a


def compute_jacobian(h0: torch.Tensor, c: torch.Tensor, params: ToyParams) -> torch.Tensor:
    h = h0.detach().clone().requires_grad_(True)

    def f(h_input: torch.Tensor) -> torch.Tensor:
        lambda_out, _, _ = forward(h_input, c, params)
        return lambda_out

    return torch.autograd.functional.jacobian(f, h, create_graph=False, vectorize=False)

