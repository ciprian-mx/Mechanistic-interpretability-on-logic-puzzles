"""Prompt formatting and yes/no answer-token resolution for Qwen3.5 / Qwen3 models."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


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
    system_prompt: str | None = None,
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
    """Find the token ids of "yes" and "no" in every spelling that is one token.

    The primary pair is the first spelling for which BOTH words are one token, so
    the two sides always match (" yes" with " no", never " Yes" with " no"). The
    other spellings are returned as variants, for a robustness check.
    """
    after_prefill_comes_a_space = bool(assistant_prefill) and not assistant_prefill[-1].isspace()
    lead, other = (" ", "") if after_prefill_comes_a_space else ("", " ")
    spellings = [
        (lead + "yes", lead + "no"),
        (lead + "Yes", lead + "No"),
        (other + "yes", other + "no"),
        (other + "Yes", other + "No"),
        (lead + "YES", lead + "NO"),
        (other + "YES", other + "NO"),
    ]

    inspection_rows: list[dict[str, Any]] = []

    def single_token_id(text: str, polarity: str) -> int | None:
        ids = tokenizer.encode(text, add_special_tokens=False)
        pieces = [tokenizer.decode([i]) for i in ids]
        # Decoding back rules out an "unknown word" token, which would stand for anything.
        is_single = len(ids) == 1 and pieces[0].strip() == text.strip()
        inspection_rows.append(
            {
                "polarity": polarity,
                "candidate": repr(text),
                "token_ids": ids,
                "n_tokens": len(ids),
                "is_single_token": is_single,
                "decoded_pieces": pieces,
            }
        )
        return int(ids[0]) if is_single else None

    yes: dict[int, str] = {}
    no: dict[int, str] = {}
    primary: tuple[int, str, int, str] | None = None
    for yes_text, no_text in spellings:
        yes_id = single_token_id(yes_text, "yes")
        no_id = single_token_id(no_text, "no")
        if yes_id is not None:
            yes.setdefault(yes_id, yes_text)
        if no_id is not None:
            no.setdefault(no_id, no_text)
        if primary is None and yes_id is not None and no_id is not None:
            primary = (yes_id, yes_text, no_id, no_text)

    if primary is None:
        raise ValueError(
            f"No spelling of yes/no is a single token on both sides. Inspection: {inspection_rows}"
        )
    return YesNoTokens(
        yes_primary_id=primary[0],
        yes_primary_str=primary[1],
        no_primary_id=primary[2],
        no_primary_str=primary[3],
        yes_variant_ids=list(yes),
        yes_variant_strs=list(yes.values()),
        no_variant_ids=list(no),
        no_variant_strs=list(no.values()),
        inspection_rows=inspection_rows,
    )


# "Answer: yes or no" only repeats the instruction, so it does not count.
_FINAL_ANSWER = re.compile(
    r"answer\s*[:\-]?\s*[\s*_\"'`(\[{]*\b(yes|no)\b(?!\s+or\s+(?:yes|no)\b)", re.IGNORECASE
)


def parse_final_answer(text: str) -> str | None:
    """Return the last "Answer: yes/no" in a freely written reply, or None."""
    found = _FINAL_ANSWER.findall(text)
    return found[-1].lower() if found else None
