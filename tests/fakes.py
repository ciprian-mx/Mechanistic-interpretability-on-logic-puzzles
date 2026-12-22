"""Stand-ins for the real model and tokenizer, so tests run in seconds on a CPU."""

from __future__ import annotations

import re
from collections.abc import Callable
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from src.part_data import ParsedPuzzle, build_puzzle

# Splits text like the Qwen tokenizer: a word keeps the space before it.
_PIECES = r"[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

# The layout of the Qwen3.5 chat template for one user message.
_CHAT_TEMPLATE = (
    "{%- for m in messages %}{{- '<|im_start|>' + m.role + '\n' + (m.content|trim) + '<|im_end|>\n' }}{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}{{- '<think>\n\n</think>\n\n' }}"
    "{%- else %}{{- '<think>\n' }}{%- endif %}{%- endif %}"
)


def make_tokenizer(texts: list[str]) -> PreTrainedTokenizerFast:
    """A real fast tokenizer with one token per word of ``texts`` (plus the answer words)."""
    splitter = pre_tokenizers.Split(Regex(_PIECES), behavior="isolated")
    words = [" yes", " no", "yes", "no", " Yes", " No", " true", " false", " honest", " lying"]
    words += ["user", "assistant", "system", "\n", "\n\n", "Answer", ":", " or", '".']
    for text in texts:
        words += [piece for piece, _ in splitter.pre_tokenize_str(text)]
    vocab = {word: i for i, word in enumerate(dict.fromkeys(["<unk>", *words]))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = splitter
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(
        [AddedToken(t, normalized=False) for t in ("<|endoftext|>", "<|im_start|>", "<|im_end|>")]
    )
    tokenizer.add_tokens([AddedToken(t, normalized=False) for t in ("<think>", "</think>")])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, eos_token="<|im_end|>", pad_token="<|endoftext|>", unk_token="<unk>"
    )
    fast.chat_template = _CHAT_TEMPLATE
    return fast


class _Norm(nn.Module):
    """The final norm of Qwen3.5: RMS norm scaled by (1 + weight)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x.float()
        return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + self.weight.float())).type_as(
            x
        )


class _PlantedLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.write: torch.Tensor | None = None
        self.rotate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.rotate is not None:
            x = x @ self.rotate
        return x + self.write


# A thought says how strongly a layer believes "yes" (+1) or "no" (-1) at the answer.
Thought = Callable[[ParsedPuzzle, int], float]


class PlantedModel(nn.Module):
    """A fake language model whose thoughts are known in advance.

    It solves the puzzle with the real solver and then writes a yes/no signal of our
    choice into its hidden states, layer by layer. The analysis must find exactly what was
    planted: no more and no less.

    Until layer ``turn_at`` all states are stored in a rotated space, like the "drift" of
    early layers in real models. A plain lens is blind there; the matching Jacobian lens
    (``jacobians``) is not.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerFast,
        answer_thought: Thought,
        witness_thought: Callable[[ParsedPuzzle, str, int], float] | None = None,
        n_layers: int = 12,
        d_model: int = 32,
        turn_at: int = 0,
        noise: float = 0.3,
    ):
        super().__init__()
        self.tokenizer, self.answer_thought, self.witness_thought = tokenizer, answer_thought, witness_thought
        self.noise, self.turn_at = noise, turn_at
        generator = torch.Generator().manual_seed(0)
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=len(tokenizer),
            layer_types=["full_attention" if i % 4 == 3 else "linear_attention" for i in range(n_layers)],
        )
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(len(tokenizer), d_model)
        self.model.layers = nn.ModuleList(_PlantedLayer() for _ in range(n_layers))
        self.model.norm = _Norm(d_model)
        self.lm_head = nn.Linear(d_model, len(tokenizer), bias=False)
        self.lm_head.weight.data = torch.randn(len(tokenizer), d_model, generator=generator)
        yes, no = (tokenizer.encode(w, add_special_tokens=False)[0] for w in (" yes", " no"))
        direction = self.lm_head.weight.data[yes] - self.lm_head.weight.data[no]
        self.direction = direction / direction.norm()
        base = torch.randn(d_model, generator=generator)
        self.base = 6 * (base - (base @ self.direction) * self.direction)
        self.rotation = torch.linalg.qr(torch.randn(d_model, d_model, generator=generator)).Q
        if turn_at:
            self.model.layers[turn_at].rotate = self.rotation

    @property
    def jacobians(self) -> dict[int, torch.Tensor]:
        """The exact Jacobian lens of this model (a linear map, so it is known)."""
        eye = torch.eye(self.config.hidden_size)
        return {
            layer: (self.rotation.T if layer < self.turn_at else eye).half()
            for layer in range(len(self.model.layers) - 1)
        }

    def _signal(self, ids: list[int]) -> np.ndarray:
        """Belief per layer and token: ``[n_layers, n_tokens]``."""
        text = self.tokenizer.decode(ids)
        prompt = re.search(
            r'The following is a reasoning puzzle.*?Answer: (?:yes or no|no or yes)"\.', text, re.S
        )
        puzzle = build_puzzle("fake", prompt.group(0))
        n_layers = len(self.model.layers)
        signal = np.zeros((n_layers, len(ids)))
        signal[:, -1] = [self.answer_thought(puzzle, layer) for layer in range(n_layers)]
        if self.witness_thought is not None:
            tokens = [self.tokenizer.decode([i]) for i in ids]
            breaks = [i for i, t in enumerate(tokens) if "\n" in t and tokens[i - 1] != ":"]
            first = next(i for i, t in enumerate(tokens) if t == "Witness")
            ends = [i for i in breaks if i > first][: len(puzzle.statements)]
            for (speaker, _), end in zip(puzzle.statements, ends):
                signal[:, end] = [self.witness_thought(puzzle, speaker, layer) for layer in range(n_layers)]
        # Every prompt gets its own fixed offset, like real prompts do.
        offset = np.random.default_rng(sum((i + 1) * t for i, t in enumerate(ids))).normal(0, self.noise)
        return signal + offset

    def forward(self, input_ids, attention_mask=None, use_cache=False, logits_to_keep=0):
        signal = np.stack([self._signal(ids) for ids in input_ids.tolist()], axis=1)
        beliefs = torch.from_numpy(signal).float()[..., None] * self.direction  # [layer, batch, token, d]
        previous = torch.zeros_like(beliefs[0])
        for layer, (module, now) in enumerate(zip(self.model.layers, beliefs)):
            change = now - previous
            module.write = change @ self.rotation.T if layer < self.turn_at else change
            previous = now
        start = self.base @ self.rotation.T if self.turn_at else self.base
        states = self.model.embed_tokens(input_ids) * 0 + start
        for module in self.model.layers:
            states = module(states)
        states = self.model.norm(states[:, -logits_to_keep:])
        return SimpleNamespace(logits=self.lm_head(states))


def truth(depth: int) -> float:
    """+1 if a chain of this depth makes the main witness believable, else -1."""
    return 1.0 if depth % 2 == 0 else -1.0
