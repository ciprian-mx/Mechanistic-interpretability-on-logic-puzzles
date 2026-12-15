"""Prompt formatting and yes/no answer-token resolution for Qwen3.5 / Qwen3 models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class YesNoTokens:
    """Resolved vocabulary token IDs for binary 'yes' vs 'no' readout."""

    yes_primary_id: int
    yes_primary_str: str
    no_primary_id: int
    no_primary_str: str
    yes_variant_ids: list[int]
    yes_variant_strs: list[str]
    no_variant_ids: list[int]
    no_variant_strs: list[str]
    inspection_rows: list[dict[str, Any]]


def format_binary_chat_prompt(
    tokenizer: Any,
    binary_prompt: str,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    system_prompt: Optional[str] = None,
) -> str:
    """Format a PART binary prompt into a direct-answer chat prompt.

    For Qwen3.5 / Qwen3 models, ``enable_thinking=False`` disables the explicit
    ``<think>`` chain-of-thought block so the forward pass performs direct
    reasoning. Appending ``assistant_prefill="Answer:"`` (without trailing space)
    aligns the final token position directly before the model's BPE ``" yes"`` /
    ``" no"`` prediction.
    """
    messages: list[dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": binary_prompt})

    apply_fn = getattr(tokenizer, "apply_chat_template", None)
    has_template = bool(getattr(tokenizer, "chat_template", None))

    if callable(apply_fn) and has_template:
        try:
            rendered = apply_fn(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            )
        except TypeError:
            # Fallback for tokenizers whose chat template does not take enable_thinking
            rendered = apply_fn(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
    else:
        # Clean plain-text fallback (e.g., base models or minimal test tokenizers)
        prefix = f"{system_prompt}\n\n" if system_prompt else ""
        rendered = f"{prefix}{binary_prompt}\n"

    if assistant_prefill:
        rendered = f"{rendered}{assistant_prefill}"
    return rendered


def resolve_yes_no_tokens(
    tokenizer: Any,
    assistant_prefill: str = "Answer:",
) -> YesNoTokens:
    """Inspect and resolve single-token IDs for 'yes' and 'no' answer variants.

    Checks leading-space and bare capitalization variants, verifies single-token
    encoding, selects the natural primary pair given ``assistant_prefill``, and
    returns deduplicated variant sets for log-sum-exp robustness checks.
    """
    expects_leading_space = bool(assistant_prefill) and not assistant_prefill[-1].isspace()

    if expects_leading_space:
        yes_candidates = [" yes", " Yes", "yes", "Yes", " YES", "YES"]
        no_candidates = [" no", " No", "no", "No", " NO", "NO"]
    else:
        yes_candidates = ["yes", "Yes", " yes", " Yes", "YES", " YES"]
        no_candidates = ["no", "No", " no", " No", "NO", " NO"]

    inspection_rows: list[dict[str, Any]] = []

    def _collect(candidates: list[str], polarity: str) -> tuple[list[int], list[str]]:
        ids: list[int] = []
        strs: list[str] = []
        seen: set[int] = set()
        for text in candidates:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            is_single = len(encoded) == 1
            decoded = [tokenizer.decode([tid]) for tid in encoded]
            inspection_rows.append(
                {
                    "polarity": polarity,
                    "candidate": repr(text),
                    "token_ids": encoded,
                    "n_tokens": len(encoded),
                    "is_single_token": is_single,
                    "decoded_pieces": decoded,
                }
            )
            if is_single and encoded[0] not in seen:
                seen.add(encoded[0])
                ids.append(int(encoded[0]))
                strs.append(text)
        return ids, strs

    yes_ids, yes_strs = _collect(yes_candidates, "yes")
    no_ids, no_strs = _collect(no_candidates, "no")

    if not yes_ids or not no_ids:
        raise ValueError(
            "Could not find single-token encodings for both 'yes' and 'no'. "
            f"Inspection: {inspection_rows}"
        )

    return YesNoTokens(
        yes_primary_id=yes_ids[0],
        yes_primary_str=yes_strs[0],
        no_primary_id=no_ids[0],
        no_primary_str=no_strs[0],
        yes_variant_ids=yes_ids,
        yes_variant_strs=yes_strs,
        no_variant_ids=no_ids,
        no_variant_strs=no_strs,
        inspection_rows=inspection_rows,
    )
