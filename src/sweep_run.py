"""Experiment 02, step 2: ask the model every prompt and read the lenses.

Each prompt is read at two kinds of tokens:
  - the end of every sentence: has the model worked out whether this witness is believed?
  - the tail: every token from the question mark to "Answer:", where the answer forms.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from .lenses import Lens, Readout, read_vocabulary, read_words, top_words
from .model_utils import LoadedModelInfo, collect_states, equal_length_batches, write_replies
from .prompts import YesNoTokens, format_binary_chat_prompt, parse_final_answer
from .sweep_puzzles import SweepPrompt

# At the end of a sentence "yes/no" may be the wrong question, so two other ways of
# saying "believed" against "not believed" are read there as well.
WORD_PAIRS = ((" yes", " no"), (" true", " false"), (" honest", " lying"))


@dataclass
class TokenizedPrompt:
    """Token ids of one chat prompt and the tokens at which it is read."""

    ids: list[int]
    sentence_ends: list[int]  # the line break after each witness statement
    tail: list[int]  # from the end of the question to the last token


def tokenize_sweep_prompt(
    tokenizer: Any, prompt: SweepPrompt, assistant_prefill: str = "Answer:"
) -> TokenizedPrompt:
    """Tokenize a prompt and find the tokens at which it is read."""
    chat = format_binary_chat_prompt(
        tokenizer, prompt.text, enable_thinking=False, assistant_prefill=assistant_prefill
    )
    encoded = tokenizer(chat, add_special_tokens=False, return_offsets_mapping=True)
    token_ends = np.array([end for _, end in encoded["offset_mapping"]])

    def token_at(character: int) -> int:
        """The token that contains this character of the chat text."""
        return int(np.searchsorted(token_ends, character, side="right"))

    start = chat.index(prompt.text)
    header = "following facts:\n\n"
    line_break = start + prompt.text.index(header) + len(header) - 1
    sentence_ends = []
    for speaker, said in prompt.puzzle.statements:
        line_break += len(f"Witness {speaker} says that {said}") + 1
        sentence_ends.append(token_at(line_break))
    question_end = chat.index("?\n", line_break) + 1
    ids = encoded["input_ids"]
    return TokenizedPrompt(ids, sentence_ends, list(range(token_at(question_end), len(ids))))


@dataclass
class SweepReadings:
    """Everything measured in the sweep. Arrays follow the row order of ``table``."""

    table: pd.DataFrame  # one row per prompt: design, correct answer, the model's answer
    tail_gap: np.ndarray  # [prompt, lens, layer, tail token]: logit(" yes") - logit(" no")
    sentence_gap: np.ndarray  # [prompt, lens, layer, sentence, word pair]
    lens_names: list[str]
    word_pairs: list[str]  # e.g. "true/false"
    tail_tokens: list[str]  # text of the tail tokens, the last one being the answer position

    @property
    def n_layers(self) -> int:
        return self.tail_gap.shape[2]

    def lens_index(self, name: str) -> int:
        return self.lens_names.index(name)


def load_answer_readings(folder: str | Path) -> SweepReadings:
    """Open a finished run again, without the model. Only the answer position is available.

    ``folder`` must hold ``answers.csv``, ``readings_answer.npz`` and ``run_info.json``. The
    readings at all other tokens are in ``readings.npz``, which is much larger.
    """
    folder = Path(folder)
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    with np.load(folder / "readings_answer.npz") as saved:
        gap = saved["gap"]
    return SweepReadings(
        table=pd.read_csv(folder / "answers.csv"),
        tail_gap=gap[..., None],
        sentence_gap=np.zeros((*gap.shape, 0, 0)),
        lens_names=["Plain", *info["lens_info"]],
        word_pairs=[],
        tail_tokens=info["tail_tokens"][-1:],
    )


def usable_word_pairs(tokenizer: Any, yes_no: YesNoTokens) -> dict[str, tuple[int, int]]:
    """Token ids of the word pairs; a pair is dropped if a word is not one token."""
    pairs = {"yes/no": (yes_no.yes_primary_id, yes_no.no_primary_id)}
    for good, bad in WORD_PAIRS[1:]:
        ids = [tokenizer.encode(word, add_special_tokens=False) for word in (good, bad)]
        if all(len(i) == 1 for i in ids):
            pairs[f"{good.strip()}/{bad.strip()}"] = (ids[0][0], ids[1][0])
    return pairs


def run_sweep(
    model_info: LoadedModelInfo,
    readout: Readout,
    prompts: Sequence[SweepPrompt],
    lenses: Sequence[Lens],
    yes_no: YesNoTokens,
    assistant_prefill: str = "Answer:",
    batch_size: int = 32,
    show_progress: bool = True,
) -> SweepReadings:
    """Ask every prompt once and read all lenses at every layer."""
    tokenizer = model_info.tokenizer
    tokenized = [tokenize_sweep_prompt(tokenizer, p, assistant_prefill) for p in prompts]
    n_sentences, n_tail = len(tokenized[0].sentence_ends), len(tokenized[0].tail)
    if any(len(t.tail) != n_tail for t in tokenized):
        raise ValueError("The tail (question mark to answer) differs in length between prompts.")

    pairs = usable_word_pairs(tokenizer, yes_no)
    word_ids = [word_id for pair in pairs.values() for word_id in pair]
    shape = (len(prompts), len(lenses), model_info.n_layers)
    tail_gap = np.empty((*shape, n_tail), dtype=np.float32)
    sentence_gap = np.empty((*shape, n_sentences, len(pairs)), dtype=np.float32)
    answer_mass = np.empty(len(prompts))

    batches = equal_length_batches([len(t.ids) for t in tokenized], batch_size)
    for batch in tqdm(batches, desc="Depth sweep", disable=not show_progress):
        input_ids = torch.tensor([tokenized[i].ids for i in batch], device=model_info.device)
        positions = torch.tensor([tokenized[i].sentence_ends + tokenized[i].tail for i in batch])
        states, model_logits = collect_states(model_info, input_ids, torch.ones_like(input_ids), positions)
        chances = model_logits.float().softmax(-1)
        both = [*yes_no.yes_variant_ids, *yes_no.no_variant_ids]
        answer_mass[batch] = chances[:, both].sum(-1).cpu().numpy()
        for number, lens in enumerate(lenses):
            words = read_words(states, lens, readout, word_ids)  # [layer, prompt, token, word]
            gaps = (words[..., 0::2] - words[..., 1::2]).movedim(0, 1).cpu().numpy()
            sentence_gap[batch, number] = gaps[:, :, :n_sentences]
            tail_gap[batch, number] = gaps[:, :, n_sentences:, 0]

    # At the last layer every lens is the model itself, so the first lens gives the answer.
    final_gap = tail_gap[:, 0, -1, -1].astype(float)
    table = pd.DataFrame(
        {
            "id": [p.puzzle.id for p in prompts],
            "family": [p.family for p in prompts],
            "order": [p.order for p in prompts],
            "accuser": [p.accuser for p in prompts],
            "answer_format": [p.answer_format for p in prompts],
            "depth": [p.depth for p in prompts],
            "edit": [p.edit for p in prompts],
            "correct_answer": [p.puzzle.binary_label for p in prompts],
            "n_tokens": [len(t.ids) for t in tokenized],
            "gap": final_gap,
            "says_yes": (final_gap > 0).astype(int),
            "p_yes_or_no": answer_mass,
        }
    )
    table["correct"] = (table["says_yes"] == (table["correct_answer"] == "yes")).astype(int)
    return SweepReadings(
        table=table,
        tail_gap=tail_gap,
        sentence_gap=sentence_gap,
        lens_names=[lens.name for lens in lenses],
        word_pairs=list(pairs),
        tail_tokens=[tokenizer.decode([tokenized[0].ids[i]]) for i in tokenized[0].tail],
    )


def lens_quality(
    model_info: LoadedModelInfo,
    readout: Readout,
    prompts: Sequence[SweepPrompt],
    lenses: Sequence[Lens],
    yes_no: YesNoTokens,
    assistant_prefill: str = "Answer:",
) -> pd.DataFrame:
    """How close is each lens to the model's final output, layer by layer?

    Read at the answer position. ``kl`` is 0 for a perfect match (in nats), and
    ``p_yes_or_no`` is the chance that the lens gives to any spelling of yes or no.
    """
    both = [*yes_no.yes_variant_ids, *yes_no.no_variant_ids]
    rows = []
    for prompt in prompts:
        ids = tokenize_sweep_prompt(model_info.tokenizer, prompt, assistant_prefill).ids
        input_ids = torch.tensor([ids], device=model_info.device)
        states, _ = collect_states(model_info, input_ids, torch.ones_like(input_ids), torch.tensor([[-1]]))
        for lens in lenses:
            log_p = read_vocabulary(states[:, 0, 0], lens, readout).log_softmax(-1)
            kl = (log_p[-1].exp() * (log_p[-1] - log_p)).sum(-1).clamp(min=0)
            frame = pd.DataFrame(
                {
                    "lens": lens.name,
                    "layer": range(model_info.n_layers),
                    "kl": kl.cpu().numpy(),
                    "p_yes_or_no": log_p[:, both].exp().sum(-1).cpu().numpy(),
                }
            )
            rows.append(frame)
    return pd.concat(rows).groupby(["lens", "layer"], as_index=False, sort=False).mean()


def words_by_layer(
    model_info: LoadedModelInfo,
    readout: Readout,
    prompt: SweepPrompt,
    lenses: Sequence[Lens],
    layers: Sequence[int],
    tail_token: int = -1,
    k: int = 5,
    assistant_prefill: str = "Answer:",
) -> pd.DataFrame:
    """The top words of each lens at one tail token of one prompt, to read by eye."""
    tokenized = tokenize_sweep_prompt(model_info.tokenizer, prompt, assistant_prefill)
    input_ids = torch.tensor([tokenized.ids], device=model_info.device)
    states, _ = collect_states(
        model_info,
        input_ids,
        torch.ones_like(input_ids),
        torch.tensor([[tokenized.tail[tail_token]]]),
    )
    columns = {}
    for lens in lenses:
        logits = read_vocabulary(states[:, 0, 0], lens, readout)
        columns[lens.name] = [
            " | ".join(w.strip() or repr(w) for w in top_words(logits[layer], model_info.tokenizer, k))
            for layer in layers
        ]
    return pd.DataFrame(columns, index=pd.Index([f"L{layer}" for layer in layers], name="layer"))


def run_free_answers(
    model_info: LoadedModelInfo,
    prompts: Sequence[SweepPrompt],
    max_new_tokens: int = 1500,
    batch_size: int = 24,
    show_progress: bool = True,
) -> pd.DataFrame:
    """Ask the same prompts without forcing a quick answer, so the model may reason in words.

    ``correct`` is empty for replies that were cut off before they gave an answer. Counting
    them as wrong would punish long chains, which need longer replies.
    """
    chats = [
        format_binary_chat_prompt(model_info.tokenizer, p.text, enable_thinking=False, assistant_prefill="")
        for p in prompts
    ]
    replies = write_replies(model_info, chats, max_new_tokens, batch_size, show_progress)
    answers = [parse_final_answer(text) for text, _ in replies]
    correct = [
        float(answer == p.puzzle.binary_label) if answer or finished else np.nan
        for answer, (_, finished), p in zip(answers, replies, prompts)
    ]
    return pd.DataFrame(
        {
            "id": [p.puzzle.id for p in prompts],
            "family": [p.family for p in prompts],
            "order": [p.order for p in prompts],
            "answer_format": [p.answer_format for p in prompts],
            "depth": [p.depth for p in prompts],
            "correct_answer": [p.puzzle.binary_label for p in prompts],
            "free_answer": [answer or "none" for answer in answers],
            "finished": [finished for _, finished in replies],
            "correct": correct,
            "reply": [text for text, _ in replies],
        }
    )
