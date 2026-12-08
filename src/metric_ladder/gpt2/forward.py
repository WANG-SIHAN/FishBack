from __future__ import annotations

from typing import Dict, Optional

import torch


def model_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float64":
        return torch.float64
    raise ValueError(f"Unsupported dtype: {name}")


def load_model_and_tokenizer(
    model_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    cache_dir: Optional[str] = None,
    attn_implementation: str = "eager",
):
    from transformers import GPT2LMHeadModel, GPT2Tokenizer

    tokenizer = GPT2Tokenizer.from_pretrained(model_name, cache_dir=cache_dir)
    kwargs = {"cache_dir": cache_dir, "torch_dtype": dtype}
    if attn_implementation != "default":
        kwargs["attn_implementation"] = attn_implementation
    try:
        model = GPT2LMHeadModel.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = GPT2LMHeadModel.from_pretrained(model_name, **kwargs)
    if attn_implementation != "default":
        try:
            model.config._attn_implementation = attn_implementation
            for module in model.modules():
                if hasattr(module, "config"):
                    module.config._attn_implementation = attn_implementation
        except Exception:
            pass
    model.to(device)
    model.eval()
    model.config.use_cache = False
    for param in model.parameters():
        param.requires_grad_(False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def block_hidden(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "hidden_states"):
        return output.hidden_states
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def replace_position(hidden: torch.Tensor, h_new: torch.Tensor, position: int) -> torch.Tensor:
    mask = torch.zeros_like(hidden)
    mask[0, int(position), :] = 1.0
    h_view = h_new.view(1, 1, -1).to(device=hidden.device, dtype=hidden.dtype)
    return hidden * (1.0 - mask) + h_view * mask


def replace_block_output(output, h_new: torch.Tensor, position: int):
    if isinstance(output, tuple):
        hidden = replace_position(output[0], h_new, position)
        return (hidden, *output[1:])
    if isinstance(output, list):
        hidden = replace_position(output[0], h_new, position)
        return [hidden, *output[1:]]
    return replace_position(output, h_new, position)


@torch.no_grad()
def capture_block_output(model, input_ids: torch.Tensor, layer_idx: int) -> torch.Tensor:
    holder: Dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        holder["hidden"] = block_hidden(output).detach()

    handle = model.transformer.h[int(layer_idx)].register_forward_hook(hook)
    try:
        _ = model(input_ids=input_ids, output_hidden_states=False, use_cache=False)
    finally:
        handle.remove()
    if "hidden" not in holder:
        raise RuntimeError(f"Failed to capture block output at layer {layer_idx}.")
    return holder["hidden"]


@torch.no_grad()
def forward_with_hook(model, input_ids: torch.Tensor, layer_idx: int, h_new: torch.Tensor, position: int) -> tuple[torch.Tensor, torch.Tensor]:
    captured: Dict[str, torch.Tensor] = {}

    def steer_hook(_module, _inputs, output):
        return replace_block_output(output, h_new, position)

    def capture_z_hook(_module, _inputs, output):
        captured["z"] = output[0, int(position), :].detach()

    h1 = model.transformer.h[int(layer_idx)].register_forward_hook(steer_hook)
    h2 = model.transformer.ln_f.register_forward_hook(capture_z_hook)
    try:
        outputs = model(input_ids=input_ids, output_hidden_states=False, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    if "z" not in captured:
        raise RuntimeError("Failed to capture final z from ln_f hook.")
    logits = outputs.logits[0, int(position), :].detach().float()
    return logits, captured["z"].float()


def forward_with_hook_grad(model, input_ids: torch.Tensor, layer_idx: int, h_input: torch.Tensor, position: int) -> tuple[torch.Tensor, torch.Tensor]:
    captured: Dict[str, torch.Tensor] = {}

    def steer_hook(_module, _inputs, output):
        return replace_block_output(output, h_input, position)

    def capture_z_hook(_module, _inputs, output):
        captured["z"] = output[0, int(position), :]

    h1 = model.transformer.h[int(layer_idx)].register_forward_hook(steer_hook)
    h2 = model.transformer.ln_f.register_forward_hook(capture_z_hook)
    try:
        outputs = model(input_ids=input_ids, output_hidden_states=False, use_cache=False)
    finally:
        h1.remove()
        h2.remove()
    if "z" not in captured:
        raise RuntimeError("Failed to capture differentiable final z from ln_f hook.")
    return outputs.logits[0, int(position), :].float(), captured["z"].float()


@torch.no_grad()
def full_logits(model, input_ids: torch.Tensor, position: int) -> torch.Tensor:
    outputs = model(input_ids=input_ids, output_hidden_states=False, use_cache=False)
    return outputs.logits[0, int(position), :].detach().float()


@torch.no_grad()
def hook_sanity_check(
    model,
    input_ids: torch.Tensor,
    layer_idx: int,
    h_0: torch.Tensor,
    position: int,
    *,
    threshold: float,
) -> dict:
    logits_full = full_logits(model, input_ids, position)
    logits_hook, z_hook = forward_with_hook(model, input_ids, layer_idx, h_0, position)
    diff = logits_full.float() - logits_hook.float()
    rel = torch.linalg.norm(diff) / torch.linalg.norm(logits_full.float()).clamp_min(1e-30)
    max_abs = torch.max(torch.abs(diff))
    return {
        "passed": bool(float(rel.detach().cpu().item()) < float(threshold)),
        "rel_error": float(rel.detach().cpu().item()),
        "max_abs_diff": float(max_abs.detach().cpu().item()),
        "z_norm": float(torch.linalg.norm(z_hook.float()).detach().cpu().item()),
        "threshold": float(threshold),
        "forward_mode": "hook",
    }

