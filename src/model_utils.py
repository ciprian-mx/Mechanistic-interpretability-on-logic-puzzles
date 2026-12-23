"""Load a model, find its parts, and read its hidden states with nnsight.

Works for Qwen/Qwen3.5-4B (a hybrid: 24 Gated DeltaNet layers and 8 full
attention layers) and for standard transformers such as Qwen/Qwen3-4B.
"""

from __future__ import annotations

import inspect
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import try_to_load_from_cache
from nnsight import NNsight
from tqdm.auto import tqdm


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
    revision: str | None = None  # exact commit of the weights on the Hugging Face Hub, if known

    @property
    def device(self) -> torch.device:
        """Device on which token ids must be placed."""
        return next(self.hf_model.parameters()).device

    def summary_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "revision": self.revision,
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
    raise AttributeError(f"Could not locate decoder layers on model class {type(hf_model).__name__}.")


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
        final_norm = getattr(backbone, "norm", None) or backbone.final_layernorm
        embed_tokens = backbone.embed_tokens
    elif hasattr(backbone, "h"):
        layers = backbone.h
        final_norm = backbone.ln_f
        embed_tokens = backbone.wte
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
        getattr(text_cfg, "hidden_size", None) or getattr(text_cfg, "n_embd", None) or lm_head.weight.shape[1]
    )
    vocab_size = int(getattr(text_cfg, "vocab_size", None) or lm_head.weight.shape[0])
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
    revision: str | None = None,
) -> LoadedModelInfo:
    """Load a Hugging Face model for analysis (eval mode, no gradients).

    Loaders are tried in order, and a failed attempt is printed, never hidden:
      1. ``Qwen3_5ForCausalLM``: the language model without the vision tower.
      2. ``AutoModelForCausalLM``: the usual text-only class.
      3. ``AutoModelForImageTextToText``: the full multimodal model.
    """
    import transformers
    from transformers import AutoConfig, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model_type = getattr(AutoConfig.from_pretrained(model_id, revision=revision), "model_type", "")
    commit = _downloaded_commit(model_id, revision)

    loaders = ["AutoModelForImageTextToText"]
    if prefer_text_only:
        loaders.insert(0, "AutoModelForCausalLM")
        if model_type.startswith("qwen3_5"):
            loaders.insert(0, "Qwen3_5ForCausalLM")

    errors: list[str] = []
    for name in loaders:
        try:
            hf_model = getattr(transformers, name).from_pretrained(
                model_id,
                revision=revision,
                dtype=getattr(torch, dtype) if isinstance(dtype, str) else dtype,
                device_map=device_map,
            )
            info = wrap_existing_model(hf_model, tokenizer, model_id=model_id)
            info.revision = commit
            return info
        except Exception as exc:  # depends on the installed transformers version
            errors.append(f"{name}: {exc}")
            print(f"Could not load {model_id!r} with {name}; trying the next loader.")
    raise RuntimeError(f"Failed to load {model_id!r}. Attempts:\n" + "\n".join(errors))


def _downloaded_commit(model_id: str, revision: str | None) -> str | None:
    """The exact commit of a downloaded model: the download cache keeps each commit in its own folder.

    The loaded model does not know it: its config is only the text part of the original one.
    """
    if Path(model_id).is_dir():
        return None
    config = try_to_load_from_cache(model_id, "config.json", revision=revision)
    return Path(config).parent.name if isinstance(config, str) else None


def _first(output: Any) -> Any:
    """Decoder layers return a tensor in some versions and a tuple in others."""
    return output[0] if isinstance(output, tuple) else output


def collect_states(
    model_info: LoadedModelInfo,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the model once and keep the residual stream at the chosen tokens.

    Args:
        input_ids, attention_mask: ``[batch, n_tokens]``. Prompts in one batch must
            have the same length; that way no padding can disturb the model.
        positions: ``[batch, n_positions]`` token indices; negative ones count
            from the end, so -1 is the token that predicts the answer.

    Returns:
        states: ``[n_layers + 1, batch, n_positions, d_model]``. Index 0 is the
            embedding and index ``l + 1`` is the output of layer ``l``.
        answer_logits: ``[batch, vocab]``, the model's own output at the last token.
    """
    if not bool(attention_mask.all()):
        raise ValueError("Batch contains padding; group prompts of equal length instead.")
    nn_model = model_info.nn_model
    n_batch, n_tokens = input_ids.shape
    columns = (positions % n_tokens).to(input_ids.device)
    rows = torch.arange(n_batch, device=input_ids.device)[:, None]

    # Unembedding every token of a long prompt is slow and unused: keep the last one.
    options: dict[str, Any] = {"use_cache": False}
    if "logits_to_keep" in inspect.signature(model_info.hf_model.forward).parameters:
        options["logits_to_keep"] = 1

    saved: list[Any] = []
    with torch.no_grad():
        with nn_model.trace(input_ids=input_ids, attention_mask=attention_mask, **options):
            embed, layers, _, _ = get_backbone_components(nn_model, model_info.backbone_path)
            saved.append(_first(embed.output)[rows, columns].save())
            for layer in layers:
                saved.append(_first(layer.output)[rows, columns].save())
            answer_logits = nn_model.output.logits[:, -1].save()

    device = saved[0].device
    return torch.stack([state.to(device) for state in saved]), answer_logits


def equal_length_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Group prompt numbers so that all prompts in a batch have the same length.

    Without padding, a prompt gives the same result alone and in a batch.
    """
    by_length: dict[int, list[int]] = defaultdict(list)
    for index, length in enumerate(lengths):
        by_length[length].append(index)
    return [
        indices[start : start + batch_size]
        for _, indices in sorted(by_length.items())
        for start in range(0, len(indices), batch_size)
    ]


def write_replies(
    model_info: LoadedModelInfo,
    chat_prompts: Sequence[str],
    max_new_tokens: int = 400,
    batch_size: int = 16,
    show_progress: bool = True,
) -> list[tuple[str, bool]]:
    """Let the model reply freely (always the most likely next token).

    Returns one ``(reply, finished)`` pair per prompt; ``finished`` is False when
    the reply was cut off at ``max_new_tokens``.

    The stop token is passed on purpose: Qwen3.5-4B has no generation config, and
    its model config names ``<|endoftext|>``, so ``generate`` alone would run past
    the end of the chat reply (``<|im_end|>``).
    """
    tokenizer = model_info.tokenizer
    encoded = [tokenizer(text, add_special_tokens=False)["input_ids"] for text in chat_prompts]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    replies: list[tuple[str, bool]] = [("", False)] * len(encoded)

    batches = equal_length_batches([len(ids) for ids in encoded], batch_size)
    for batch in tqdm(batches, desc="Free replies", disable=not show_progress):
        input_ids = torch.tensor([encoded[i] for i in batch], device=model_info.device)
        with torch.no_grad():
            output = model_info.hf_model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=pad_id,
            )
        for i, new_ids in zip(batch, output[:, input_ids.shape[1] :].tolist()):
            finished = tokenizer.eos_token_id in new_ids
            if finished:
                new_ids = new_ids[: new_ids.index(tokenizer.eos_token_id)]
            replies[i] = (tokenizer.decode(new_ids, skip_special_tokens=True).strip(), finished)
    return replies
