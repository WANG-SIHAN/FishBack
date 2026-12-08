from __future__ import annotations

import contextlib
from typing import Optional

import torch


def require_qwen3_transformers() -> str:
    import transformers
    from packaging.version import Version

    installed = str(transformers.__version__)
    if Version(installed) < Version("4.51.0"):
        raise RuntimeError(
            "Qwen3 requires transformers>=4.51.0, but this environment has "
            f"transformers=={installed}. Do not upgrade the OpenVLA environment "
            "that is pinned to 4.49.0; run this experiment in a separate Qwen3 "
            "environment. The reproducibility pin for this code is "
            "transformers==4.57.3."
        )
    return installed


def load_model_and_tokenizer(
    model_name: str,
    *,
    dtype: torch.dtype,
    cache_dir: Optional[str] = None,
    device_map: str = "auto",
    device: torch.device | None = None,
    attn_implementation: str = "eager",
    local_files_only: bool = False,
):
    require_qwen3_transformers()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=cache_dir,
        trust_remote_code=True,
        local_files_only=local_files_only,
    )
    kwargs = {
        "cache_dir": cache_dir,
        "torch_dtype": dtype,
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    if device_map and device_map != "none":
        kwargs["device_map"] = device_map
    if attn_implementation != "default":
        kwargs["attn_implementation"] = attn_implementation
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    except TypeError:
        kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if not device_map or device_map == "none":
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(device)
    model.eval()
    try:
        model.config.use_cache = False
    except Exception:
        pass
    if attn_implementation != "default":
        try:
            model.config._attn_implementation = attn_implementation
            for module in model.modules():
                if hasattr(module, "config"):
                    module.config._attn_implementation = attn_implementation
        except Exception:
            pass
    for param in model.parameters():
        param.requires_grad_(False)
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer


def get_backbone(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    raise RuntimeError("Expected a Qwen3-style model with model.layers.")


def first_device(model) -> torch.device:
    return next(model.parameters()).device


@contextlib.contextmanager
def model_precision_context(model, precision: str):
    """Temporarily switch model weights for numerically sensitive G-SVD."""
    target = str(precision).lower()
    original_dtype = next(model.parameters()).dtype
    changed = target == "float32" and original_dtype != torch.float32
    meta = {
        "requested_precision": target,
        "original_dtype": str(original_dtype),
        "entered_dtype": str(original_dtype),
        "changed": bool(changed),
    }
    if changed:
        model.float()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        meta["entered_dtype"] = str(next(model.parameters()).dtype)
    try:
        yield meta
    finally:
        if changed:
            model.to(dtype=original_dtype)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


def replace_position(hidden: torch.Tensor, h_new: torch.Tensor, position: int) -> torch.Tensor:
    mask = torch.zeros_like(hidden)
    mask[:, int(position), :] = 1.0
    h_view = h_new.view(1, 1, -1).to(device=hidden.device, dtype=hidden.dtype)
    return hidden * (1.0 - mask) + h_view * mask


def block_hidden(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    if hasattr(output, "hidden_states"):
        return output.hidden_states
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def replace_block_output(output, h_new: torch.Tensor, position: int):
    if isinstance(output, tuple):
        hidden = replace_position(output[0], h_new, position)
        return (hidden, *output[1:])
    if isinstance(output, list):
        hidden = replace_position(output[0], h_new, position)
        return [hidden, *output[1:]]
    return replace_position(output, h_new, position)


class LLMTail:
    """Full-model layer-hook intervention for Qwen3.

    The older implementation manually replayed the model suffix after
    ``hidden_states[layer_idx + 1]``. This hook-based version keeps RoPE,
    masks, RMSNorm, QK-Norm, lm_head, and any Transformers implementation
    details on the model's original forward path.
    """

    def __init__(self, model, input_ids: torch.Tensor, layer_idx: int, position: int):
        self.model = model
        self.backbone = get_backbone(model)
        self.input_ids = input_ids
        self.layer_idx = int(layer_idx)
        self.position = int(position)
        self.device = input_ids.device
        self.seq_len = int(input_ids.shape[1])
        self.attention_mask_2d = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)
        captured: dict[str, torch.Tensor] = {}

        def capture_layer_hook(_module, _inputs, output):
            captured["layer_output"] = block_hidden(output).detach()

        handle = self.backbone.layers[self.layer_idx].register_forward_hook(capture_layer_hook)
        with torch.no_grad():
            try:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=self.attention_mask_2d,
                    output_hidden_states=False,
                    use_cache=False,
                )
            finally:
                handle.remove()
        if "layer_output" not in captured:
            raise RuntimeError(f"Failed to capture decoder layer {self.layer_idx} output.")
        self.logits_full = outputs.logits[0, self.position, :].detach().float()
        self.cached_hidden = captured["layer_output"]
        self.h0 = self.cached_hidden[0, self.position, :].detach().float()
        self.model_dtype = self.cached_hidden.dtype
        self.h0_source = "target_decoder_layer_forward_hook_output"

    def _run_with_hook(self, h_new: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        captured: dict[str, torch.Tensor] = {}

        def steer_hook(_module, _inputs, output):
            return replace_block_output(output, h_new, self.position)

        def norm_hook(_module, _inputs, output):
            captured["z"] = output[0, self.position, :]

        h1 = self.backbone.layers[self.layer_idx].register_forward_hook(steer_hook)
        h2 = self.backbone.norm.register_forward_hook(norm_hook)
        try:
            outputs = self.model(
                input_ids=self.input_ids,
                attention_mask=self.attention_mask_2d,
                output_hidden_states=False,
                use_cache=False,
            )
        finally:
            h1.remove()
            h2.remove()
        logits = outputs.logits[0, self.position, :].float()
        z = captured.get("z")
        if z is None:
            z = torch.zeros(self.h0.shape, device=logits.device, dtype=logits.dtype)
        return logits, z.float()

    def forward(self, h_new: torch.Tensor, *, grad: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if grad:
            return self._run_with_hook(h_new)
        with torch.no_grad():
            logits, z = self._run_with_hook(h_new)
            return logits.detach().float(), z.detach().float()

    def sanity_check(self, *, threshold: float) -> dict:
        logits_hook, z = self.forward(self.h0, grad=False)
        diff = logits_hook.float() - self.logits_full.float()
        rel = torch.linalg.norm(diff) / torch.linalg.norm(self.logits_full.float()).clamp_min(1e-30)
        max_abs = torch.max(torch.abs(diff))
        return {
            "passed": bool(float(max_abs.detach().cpu().item()) < float(threshold)),
            "max_abs_diff": float(max_abs.detach().cpu().item()),
            "rel_error": float(rel.detach().cpu().item()),
            "threshold": float(threshold),
            "z_norm": float(torch.linalg.norm(z.float()).detach().cpu().item()),
            "forward_mode": "full_model_layer_hook",
            "intervention_layer": int(self.layer_idx),
            "h0_source": self.h0_source,
        }


@torch.no_grad()
def capture_layer_output(model, input_ids: torch.Tensor, layer_idx: int, position: int | None = None) -> torch.Tensor:
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool, device=input_ids.device)
    backbone = get_backbone(model)
    captured: dict[str, torch.Tensor] = {}

    def capture_layer_hook(_module, _inputs, output):
        captured["layer_output"] = block_hidden(output).detach()

    handle = backbone.layers[int(layer_idx)].register_forward_hook(capture_layer_hook)
    try:
        _ = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=False, use_cache=False)
    finally:
        handle.remove()
    if "layer_output" not in captured:
        raise RuntimeError(f"Failed to capture decoder layer {int(layer_idx)} output.")
    hidden = captured["layer_output"]
    if position is None:
        return hidden
    return hidden[0, int(position), :].float().detach()
