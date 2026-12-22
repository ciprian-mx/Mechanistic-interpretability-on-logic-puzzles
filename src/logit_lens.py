"""Experiment 01: read "yes" against "no" at the answer, layer by layer.

``run_answer_lens`` asks the model every puzzle once and saves two tables:
  - per_layer: one row per puzzle and layer, with what the lens reads there
  - summary:   one row per puzzle, with the puzzle's facts and the final answer

The other functions score those tables. They also work on the tables saved by
older runs, so results can be re-scored without a GPU.

The central number is the gap, ``logit(" yes") - logit(" no")``. Its size at one
layer means little by itself, because a layer can shift the gap of every puzzle
together. What counts is whether the gap separates one kind of puzzle from
another, and the AUC measures exactly that (see ``stats_utils``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .lenses import Lens, PlainLens, Readout, read_vocabulary
from .model_utils import LoadedModelInfo, collect_states, write_replies
from .part_data import ParsedPuzzle, depth_bin_order
from .prompts import YesNoTokens, format_binary_chat_prompt, parse_final_answer
from .stats_utils import auc, auc_with_ci

Target = Literal["own answer", "correct answer"]


def _encode(model_info: LoadedModelInfo, text: str) -> tuple[torch.Tensor, torch.Tensor]:
    ids = model_info.tokenizer(text, add_special_tokens=False)["input_ids"]
    input_ids = torch.tensor([ids], device=model_info.device)
    return input_ids, torch.ones_like(input_ids)


def pick_diverse(puzzles: list[ParsedPuzzle], n: int) -> list[ParsedPuzzle]:
    """Pick ``n`` puzzles spread over depth, alternating "yes" and "no" puzzles."""
    by_label = {
        label: sorted((p for p in puzzles if p.binary_label == label), key=lambda p: (p.depth, p.id))
        for label in ("yes", "no")
    }
    picked = []
    for i in range(n):
        pool = by_label["yes" if i % 2 == 0 else "no"] or puzzles
        picked.append(pool[round(i / max(n - 1, 1) * (len(pool) - 1))])
    return picked


def check_prompt_and_readout(
    model_info: LoadedModelInfo,
    readout: Readout,
    puzzles: list[ParsedPuzzle],
    yes_no: YesNoTokens,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    max_new_tokens: int = 400,
) -> pd.DataFrame:
    """Compare the forced quick answer with a free reply, and check the readout.

    - ``quick_answer``: yes/no right after "Answer:", which every lens result is about.
    - ``free_answer``: what the model concludes when it may write first. The two can
      differ: the quick answer leaves no room for reasoning in words.
    - ``readout_error``: our last-layer logits minus the model's own. Only rounding
      may remain: the model computes them in bfloat16 and we use float32.
    """

    def chat(puzzle: ParsedPuzzle, prefill: str) -> str:
        return format_binary_chat_prompt(model_info.tokenizer, puzzle.binary_prompt, enable_thinking, prefill)

    replies = write_replies(model_info, [chat(p, "") for p in puzzles], max_new_tokens, show_progress=False)
    rows = []
    for puzzle, (reply, finished) in zip(puzzles, replies):
        input_ids, mask = _encode(model_info, chat(puzzle, assistant_prefill))
        states, model_logits = collect_states(model_info, input_ids, mask, torch.tensor([[-1]]))
        logits = readout.logits(states[-1, 0, 0])
        chances = logits.softmax(-1)
        gap = float(logits[yes_no.yes_primary_id] - logits[yes_no.no_primary_id])
        rows.append(
            {
                "id": puzzle.id,
                "shape": puzzle.shape,
                "depth": puzzle.depth,
                "correct_answer": puzzle.binary_label,
                "quick_answer": "yes" if gap > 0 else "no",
                "free_answer": parse_final_answer(reply) or ("none" if finished else "cut off"),
                "gap": round(gap, 3),
                "p_yes_or_no": round(
                    float(chances[yes_no.yes_primary_id] + chances[yes_no.no_primary_id]), 3
                ),
                "readout_error": round(float((logits - model_logits[0].float()).abs().max()), 3),
                "free_reply_ends": reply[-120:],
            }
        )
    return pd.DataFrame(rows)


def run_answer_lens(
    model_info: LoadedModelInfo,
    readout: Readout,
    puzzles: list[ParsedPuzzle],
    yes_no: YesNoTokens,
    lens: Lens | None = None,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read every layer at the answer position. Returns ``(per_layer, summary)``."""
    lens = lens or PlainLens()
    yes_id, no_id = yes_no.yes_primary_id, yes_no.no_primary_id
    layer_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for puzzle in tqdm(puzzles, desc=f"{lens.name} lens", disable=not show_progress):
        text = format_binary_chat_prompt(
            model_info.tokenizer, puzzle.binary_prompt, enable_thinking, assistant_prefill
        )
        input_ids, mask = _encode(model_info, text)
        states, _ = collect_states(model_info, input_ids, mask, torch.tensor([[-1]]))
        logits = read_vocabulary(states[:, 0, 0], lens, readout)  # [layers, vocab]
        log_p = logits.log_softmax(-1)
        p = log_p.exp()
        yes_all = logits[:, yes_no.yes_variant_ids].logsumexp(-1)
        no_all = logits[:, yes_no.no_variant_ids].logsumexp(-1)
        columns = {
            "logit_yes": logits[:, yes_id],
            "logit_no": logits[:, no_id],
            "logit_diff": logits[:, yes_id] - logits[:, no_id],
            "logit_diff_agg": yes_all - no_all,
            "p_yes": p[:, yes_id],
            "p_no": p[:, no_id],
            "p_answer_mass": p[:, yes_no.yes_variant_ids + yes_no.no_variant_ids].sum(-1),
            "entropy": -(p * log_p).sum(-1),
            "kl_to_final": (p[-1] * (log_p[-1] - log_p)).sum(-1).clamp(min=0),
            "top1_prob": p.max(-1).values,
        }
        frame = pd.DataFrame({name: values.cpu().numpy() for name, values in columns.items()})
        frame.insert(0, "id", puzzle.id)
        frame.insert(1, "layer", range(model_info.n_layers))
        frame.insert(2, "layer_type", model_info.layer_types)
        frame["top1_token"] = [model_info.tokenizer.decode([int(i)]) for i in p.argmax(-1)]
        layer_rows.append(frame)

        final = frame.iloc[-1]
        says_yes = bool(final["logit_diff"] > 0)
        summary_rows.append(
            {
                "id": puzzle.id,
                "binary_label": puzzle.binary_label,
                "label_int": int(puzzle.binary_label == "yes"),
                "shape": puzzle.shape,
                "depth": puzzle.depth,
                "depth_bin": puzzle.depth_bin,
                "n_relevant": puzzle.n_relevant,
                "n_total": puzzle.n_total,
                "n_irrelevant": puzzle.n_irrelevant,
                "has_irrelevant": puzzle.has_irrelevant,
                "root_in_degree": puzzle.root_in_degree,
                "is_ordered": puzzle.is_ordered,
                "chain_node_parity": puzzle.chain_node_parity,
                "attack_phrase": puzzle.attack_phrase,
                "n_tokens": int(input_ids.shape[1]),
                "final_pred": "yes" if says_yes else "no",
                "final_pred_int": int(says_yes),
                "final_correct": int(says_yes == (puzzle.binary_label == "yes")),
                "final_logit_diff": float(final["logit_diff"]),
                "final_logit_diff_agg": float(final["logit_diff_agg"]),
                "final_p_yes_rel": float(1 / (1 + np.exp(-final["logit_diff"]))),
                "final_p_answer_mass": float(final["p_answer_mass"]),
            }
        )
    return pd.concat(layer_rows, ignore_index=True), pd.DataFrame(summary_rows)


# --- Scoring the saved tables -------------------------------------------------


def gap_by_layer(per_layer: pd.DataFrame, summary: pd.DataFrame) -> pd.DataFrame:
    """The gap as a table: one row per puzzle (in the order of ``summary``), one column per layer."""
    wide = per_layer.pivot(index="id", columns="layer", values="logit_diff").loc[summary["id"]]
    return wide[[layer for layer in wide.columns if layer >= 0]]  # older runs also saved the embedding


def target_labels(summary: pd.DataFrame, target: Target) -> np.ndarray:
    """1 for "yes" and 0 for "no": the model's own final answer, or the correct one."""
    column = {"own answer": "final_pred_int", "correct answer": "label_int"}[target]
    return summary[column].to_numpy()


def auc_by_layer(
    per_layer: pd.DataFrame, summary: pd.DataFrame, target: Target, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """How well each layer's gap predicts ``target``: ``layer, auc, low, high``."""
    gaps = gap_by_layer(per_layer, summary)
    scores = auc_with_ci(gaps.to_numpy(), target_labels(summary, target), n_boot, seed)
    scores.insert(0, "layer", gaps.columns)
    return scores


def auc_by_depth(
    per_layer: pd.DataFrame, summary: pd.DataFrame, target: Target, min_per_class: int = 5
) -> pd.DataFrame:
    """AUC per depth bin (rows) and layer (columns).

    The AUC compares "yes" with "no" puzzles inside one bin, so an uneven mix of
    the two cannot fake a result. Bins with too few of either kind stay empty.
    """
    gaps = gap_by_layer(per_layer, summary)
    labels = target_labels(summary, target)
    bins = [name for name in depth_bin_order() if (summary["depth_bin"] == name).any()]
    result = pd.DataFrame(np.nan, index=pd.Index(bins, name="depth_bin"), columns=gaps.columns)
    for name in bins:
        inside = (summary["depth_bin"] == name).to_numpy()
        n_yes, n_no = labels[inside].sum(), (1 - labels[inside]).sum()
        if min(n_yes, n_no) >= min_per_class:
            result.loc[name] = auc(gaps.to_numpy()[inside], labels[inside])
    return result


def layer_contributions(
    per_layer: pd.DataFrame, summary: pd.DataFrame, n_boot: int = 1000, seed: int = 0
) -> pd.DataFrame:
    """Split each layer's work into a shared shift and a gain in information.

    - ``shared_shift``: how far the average gap moves at this layer. All puzzles
      move together, so this says nothing about any single answer.
    - ``auc_gain``: how much better the model's own final answer can be predicted
      after this layer than before it (with a 95% bootstrap interval).
    """
    gaps = gap_by_layer(per_layer, summary)
    values, labels = gaps.to_numpy(), target_labels(summary, "own answer")
    rng = np.random.default_rng(seed)
    low = high = np.full(values.shape[1] - 1, np.nan)
    if labels.min() < labels.max():  # if every answer is the same, there is nothing to predict
        samples = []
        for _ in range(n_boot):
            rows = rng.integers(0, len(labels), len(labels))
            samples.append(np.diff(auc(values[rows], labels[rows])))
        low, high = np.nanpercentile(np.array(samples), [2.5, 97.5], axis=0)
    types = per_layer.drop_duplicates("layer").set_index("layer")["layer_type"]
    layers = list(gaps.columns[1:])
    return pd.DataFrame(
        {
            "layer": layers,
            "layer_type": types.loc[layers].to_numpy(),
            "shared_shift": np.diff(values.mean(axis=0)),
            "auc_gain": np.diff(auc(values, labels)),
            "low": low,
            "high": high,
        }
    )


# --- One puzzle in detail -----------------------------------------------------


@dataclass
class TokenGrid:
    """What a lens reads at every layer, for the last tokens of one prompt."""

    puzzle: ParsedPuzzle
    lens_name: str
    prompt_tokens: list[str]
    layer_types: list[str]
    top_tokens: list[list[str]]  # [layer][token]
    gap: np.ndarray  # [layer, token]

    @property
    def final_answer(self) -> str:
        return "yes" if self.gap[-1, -1] > 0 else "no"


def run_token_grid(
    model_info: LoadedModelInfo,
    readout: Readout,
    puzzle: ParsedPuzzle,
    yes_no: YesNoTokens,
    lens: Lens | None = None,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    last_n_tokens: int = 24,
) -> TokenGrid:
    """Read every layer at each of the last tokens of one prompt."""
    lens = lens or PlainLens()
    tokenizer = model_info.tokenizer
    text = format_binary_chat_prompt(tokenizer, puzzle.binary_prompt, enable_thinking, assistant_prefill)
    input_ids, mask = _encode(model_info, text)
    n_shown = min(last_n_tokens, input_ids.shape[1])
    positions = torch.arange(-n_shown, 0)[None]
    states, _ = collect_states(model_info, input_ids, mask, positions)
    logits = read_vocabulary(states[:, 0], lens, readout)  # [layers, tokens, vocab]
    return TokenGrid(
        puzzle=puzzle,
        lens_name=lens.name,
        prompt_tokens=[tokenizer.decode([i]) for i in input_ids[0, -n_shown:].tolist()],
        layer_types=list(model_info.layer_types),
        top_tokens=[[tokenizer.decode([i]) for i in row] for row in logits.argmax(-1).tolist()],
        gap=(logits[..., yes_no.yes_primary_id] - logits[..., yes_no.no_primary_id]).cpu().numpy(),
    )
