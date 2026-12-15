"""Model loading, architecture introspection, and NNsight wrapping utilities.

Handles Qwen/Qwen3.5-4B (hybrid Gated DeltaNet + Gated Full Attention, native
multimodal or text-only CausalLM) as well as standard transformer control models
such as Qwen/Qwen3-4B.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from nnsight import NNsight


@dataclass
class LoadedModelInfo:
    """Loaded HF model, NNsight wrapper, tokenizer, and verified architecture map."""

    model_id: str
    hf_model: Any
    nn_model: NNsight
    tokenizer: Any
    backbone_path: str
    n_layers: int
    d_model: int
    vocab_size: int
    layer_types: list[str]
    full_attn_layers: list[int]
    linear_attn_layers: list[int]
    loaded_class: str
    has_vision_tower: bool

    def summary_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "loaded_class": self.loaded_class,
            "backbone_path": self.backbone_path,
            "has_vision_tower": self.has_vision_tower,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "vocab_size": self.vocab_size,
            "n_full_attn_layers": len(self.full_attn_layers),
            "n_linear_attn_layers": len(self.linear_attn_layers),
            "full_attn_layers": self.full_attn_layers,
            "linear_attn_layers": self.linear_attn_layers,
            "layer_types": self.layer_types,
        }


def _resolve_backbone_path(hf_model: Any) -> str:
    """Find the attribute path to the text transformer backbone."""
    if hasattr(hf_model, "model"):
        inner = hf_model.model
        if hasattr(inner, "language_model") and hasattr(inner.language_model, "layers"):
            return "model.language_model"
        if hasattr(inner, "layers"):
            return "model"
    if hasattr(hf_model, "language_model") and hasattr(hf_model.language_model, "layers"):
        return "language_model"
    if hasattr(hf_model, "transformer") and hasattr(hf_model.transformer, "h"):
        return "transformer"
    raise AttributeError(
        f"Could not locate decoder layers on model class {type(hf_model).__name__}."
    )


def get_submodule_by_path(root: Any, dotted_path: str) -> Any:
    """Traverse a dotted attribute path on either a PyTorch module or NNsight proxy."""
    obj = root
    for attr in dotted_path.split("."):
        obj = getattr(obj, attr)
    return obj


def get_backbone_components(root: Any, backbone_path: str) -> tuple[Any, Any, Any, Any]:
    """Return ``(embed_tokens, layers, final_norm, lm_head)`` for HF or NNsight model."""
    backbone = get_submodule_by_path(root, backbone_path)
    if hasattr(backbone, "layers"):
        layers = backbone.layers
        final_norm = getattr(backbone, "norm", None) or getattr(backbone, "final_layernorm")
        embed_tokens = getattr(backbone, "embed_tokens")
    elif hasattr(backbone, "h"):
        layers = backbone.h
        final_norm = getattr(backbone, "ln_f")
        embed_tokens = getattr(backbone, "wte")
    else:
        raise AttributeError(f"Unsupported backbone structure at {backbone_path!r}")

    lm_head = getattr(root, "lm_head", None)
    if lm_head is None and hasattr(root, "language_model"):
        lm_head = getattr(root.language_model, "lm_head", None)
    if lm_head is None:
        raise AttributeError(f"Could not locate lm_head on {type(root).__name__}")
    return embed_tokens, layers, final_norm, lm_head


def extract_layer_types(hf_model: Any, n_layers: int) -> list[str]:
    """Read hybrid layer types dynamically from model config (never hard-coded)."""
    cfg = getattr(hf_model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)

    raw_types = getattr(text_cfg, "layer_types", None)
    if raw_types is not None and len(raw_types) == n_layers:
        return [str(t) for t in raw_types]

    # Fallback: check per-layer attribute `layer_type` if present on decoder blocks
    backbone_path = _resolve_backbone_path(hf_model)
    _, layers, _, _ = get_backbone_components(hf_model, backbone_path)
    attr_types = [getattr(layer, "layer_type", None) for layer in layers]
    if all(t is not None for t in attr_types):
        return [str(t) for t in attr_types]

    # Standard dense transformer: every layer is full attention
    return ["full_attention"] * n_layers


def wrap_existing_model(
    hf_model: Any,
    tokenizer: Any,
    model_id: str = "custom",
) -> LoadedModelInfo:
    """Introspect an already-instantiated HF/PyTorch causal LM and wrap with NNsight."""
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad_(False)

    backbone_path = _resolve_backbone_path(hf_model)
    _, layers, _, lm_head = get_backbone_components(hf_model, backbone_path)
    n_layers = len(layers)

    cfg = getattr(hf_model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg)
    d_model = int(
        getattr(text_cfg, "hidden_size", None)
        or getattr(text_cfg, "n_embd", None)
        or lm_head.weight.shape[1]
    )
    vocab_size = int(
        getattr(text_cfg, "vocab_size", None) or lm_head.weight.shape[0]
    )
    layer_types = extract_layer_types(hf_model, n_layers)

    full_attn_layers = [
        i for i, t in enumerate(layer_types) if "full" in t.lower() or t.lower() == "attention"
    ]
    linear_attn_layers = [i for i in range(n_layers) if i not in full_attn_layers]
    has_vision_tower = any(
        hasattr(hf_model, attr) or (hasattr(hf_model, "model") and hasattr(hf_model.model, attr))
        for attr in ("visual", "vision_tower", "vision_model")
    )

    nn_model = NNsight(hf_model)
    return LoadedModelInfo(
        model_id=model_id,
        hf_model=hf_model,
        nn_model=nn_model,
        tokenizer=tokenizer,
        backbone_path=backbone_path,
        n_layers=n_layers,
        d_model=d_model,
        vocab_size=vocab_size,
        layer_types=layer_types,
        full_attn_layers=full_attn_layers,
        linear_attn_layers=linear_attn_layers,
        loaded_class=type(hf_model).__name__,
        has_vision_tower=has_vision_tower,
    )


def load_model_for_interp(
    model_id: str = "Qwen/Qwen3.5-4B",
    dtype: str = "bfloat16",
    device_map: str = "auto",
    prefer_text_only: bool = True,
) -> LoadedModelInfo:
    """Load a Hugging Face model in eval/no-grad mode and wrap it with NNsight.

    For ``Qwen/Qwen3.5-4B``, attempts text-only causal LM loading first
    (``Qwen3_5ForCausalLM`` / ``AutoModelForCausalLM``) to avoid loading the
    vision encoder into GPU VRAM, and falls back transparently to
    ``AutoModelForImageTextToText`` if needed on the installed ``transformers``
    commit.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype) if isinstance(dtype, str) else dtype
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    config = AutoConfig.from_pretrained(model_id)
    model_type = getattr(config, "model_type", "")

    hf_model = None
    load_errors: list[str] = []

    if prefer_text_only:
        # 1. Explicit Qwen3_5ForCausalLM if available in this transformers version
        if model_type == "qwen3_5":
            try:
                from transformers import Qwen3_5ForCausalLM

                hf_model = Qwen3_5ForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch_dtype,
                    device_map=device_map,
                )
            except Exception as exc:  # pragma: no cover - depends on HF version
                load_errors.append(f"Qwen3_5ForCausalLM: {exc}")

        # 2. Standard AutoModelForCausalLM
        if hf_model is None:
            try:
                hf_model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    dtype=torch_dtype,
                    device_map=device_map,
                )
            except Exception as exc:  # pragma: no cover - depends on HF version
                load_errors.append(f"AutoModelForCausalLM: {exc}")

    # 3. Multimodal fallback (uses text-only forward path)
    if hf_model is None:
        try:
            from transformers import AutoModelForImageTextToText

            hf_model = AutoModelForImageTextToText.from_pretrained(
                model_id,
                dtype=torch_dtype,
                device_map=device_map,
            )
        except Exception as exc:  # pragma: no cover - depends on HF version
            load_errors.append(f"AutoModelForImageTextToText: {exc}")
            raise RuntimeError(
                f"Failed to load {model_id!r}. Attempts:\n" + "\n".join(load_errors)
            ) from exc

    return wrap_existing_model(hf_model=hf_model, tokenizer=tokenizer, model_id=model_id)
