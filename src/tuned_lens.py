"""Tuned lens (Belrose et al., 2023, arXiv:2303.08112): a small learned map per layer.

For each layer it learns ``h -> h + A h + b`` so that the usual readout matches the
model's OWN final output as closely as possible. It never sees a correct answer.

What it can tell us: from which layer on the model's final answer is predictable.
What it cannot tell us: what a layer computes "on its own". The map is trained to
jump to the final output, so it may add steps that the model takes later.

``rank`` sets how much the map can do:
  - 0     only the shift ``b``. This is the control: it corrects the average offset of a
          layer and nothing else. A richer map must beat it to show anything more.
  - 64    a shift plus a rank-64 matrix (default)
  - None  a shift plus a full matrix

Training is light (thousands of tokens, not millions), so a poor result can also mean
too little training.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from tqdm.auto import tqdm

from .lenses import Readout
from .model_utils import LoadedModelInfo, collect_states
from .part_data import ParsedPuzzle
from .prompts import format_binary_chat_prompt
from .run_io import RunFolder


@dataclass(frozen=True)
class TunedLensSettings:
    """Everything that decides what a trained lens looks like."""

    rank: int | None = 64
    n_calib: int = 150
    n_val: int = 30
    tokens_per_prompt: int = 48
    epochs: int = 6
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 1e-2
    seed: int = 142

    @property
    def name(self) -> str:
        return {0: "Bias only", None: "Tuned (full rank)"}.get(self.rank, f"Tuned (rank {self.rank})")


class Translator(nn.Module):
    """``h -> h + A h + b``, which starts as "change nothing"."""

    def __init__(self, d_model: int, rank: int | None):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.matrix: nn.Module
        if rank == 0:
            self.matrix = _Zero()
        elif rank is None:
            self.matrix = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.matrix.weight)
        else:
            down, up = nn.Linear(d_model, rank, bias=False), nn.Linear(rank, d_model, bias=False)
            nn.init.normal_(down.weight, std=1 / math.sqrt(d_model))
            nn.init.zeros_(up.weight)
            self.matrix = nn.Sequential(down, up)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return states + self.matrix(states) + self.bias


class _Zero(nn.Module):
    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(states)


class TunedLens(nn.Module):
    """One translator per layer; the last layer needs none. Usable as a ``Lens``."""

    def __init__(self, n_layers: int, d_model: int, rank: int | None, name: str = "Tuned"):
        super().__init__()
        self.name = name
        self.n_layers, self.d_model, self.rank = n_layers, d_model, rank
        self.translators = nn.ModuleList(Translator(d_model, rank) for _ in range(n_layers - 1))

    def transport(self, states: torch.Tensor, layer: int) -> torch.Tensor:
        if layer == self.n_layers - 1:
            return states.float()
        return self.translators[layer](states.float())

    def save(self, path: Path, **info: Any) -> None:
        torch.save(
            {
                "shape": [self.n_layers, self.d_model, self.rank],
                "name": self.name,
                "weights": {name: value.cpu() for name, value in self.state_dict().items()},
                "info": info,
            },
            path,
        )

    @classmethod
    def load(cls, path: Path) -> tuple[TunedLens, dict[str, Any]]:
        content = torch.load(path, map_location="cpu", weights_only=True)
        lens = cls(*content["shape"], name=content["name"])
        lens.load_state_dict(content["weights"])
        return lens.eval(), content["info"]


def split_calibration_puzzles(
    all_puzzles: list[ParsedPuzzle],
    eval_puzzles: list[ParsedPuzzle],
    n_calib: int,
    n_val: int,
    max_depth: int = 35,
    seed: int = 142,
) -> tuple[list[ParsedPuzzle], list[ParsedPuzzle]]:
    """Draw training and validation puzzles that never appear in the evaluation."""
    eval_ids = {puzzle.id for puzzle in eval_puzzles}
    pool = [p for p in all_puzzles if p.id not in eval_ids and p.depth <= max_depth]
    if len(pool) < n_calib + n_val:
        raise ValueError(f"Only {len(pool)} unused puzzles; {n_calib} + {n_val} are needed.")
    order = np.random.default_rng(seed).permutation(len(pool))
    calib = [pool[i] for i in order[:n_calib]]
    val = [pool[i] for i in order[n_calib : n_calib + n_val]]
    return calib, val


def collect_calibration_states(
    model_info: LoadedModelInfo,
    puzzles: list[ParsedPuzzle],
    tokens_per_prompt: int = 48,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    seed: int = 42,
    show_progress: bool = True,
) -> torch.Tensor:
    """Hidden states at random tokens plus the last four: ``[n_layers, n_tokens, d_model]``.

    They stay in the model's own number format (bf16). Half precision (fp16) would be a
    risk here: a single value above 65,504 would silently become infinity.
    """
    rng = np.random.default_rng(seed)
    chunks = []
    for puzzle in tqdm(puzzles, desc="Calibration states", disable=not show_progress):
        text = format_binary_chat_prompt(
            model_info.tokenizer, puzzle.binary_prompt, enable_thinking, assistant_prefill
        )
        ids = model_info.tokenizer(text, add_special_tokens=False)["input_ids"]
        n_last = min(4, len(ids))
        n_random = min(tokens_per_prompt, len(ids)) - n_last
        random_part = np.sort(rng.choice(len(ids) - n_last, size=max(n_random, 0), replace=False))
        positions = np.concatenate([random_part, np.arange(len(ids) - n_last, len(ids))])
        input_ids = torch.tensor([ids], device=model_info.device)
        states, _ = collect_states(
            model_info, input_ids, torch.ones_like(input_ids), torch.from_numpy(positions)[None]
        )
        chunks.append(states[1:, 0].cpu())
    return torch.cat(chunks, dim=1)


def _final_log_probs(readout: Readout, final_states: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return readout.logits(final_states).log_softmax(-1)


def _kl(target_log_p: torch.Tensor, log_p: torch.Tensor) -> torch.Tensor:
    """KL(final layer || lens) for each token, in nats."""
    return (target_log_p.exp() * (target_log_p - log_p)).sum(-1)


@torch.no_grad()
def _score(
    readout: Readout,
    states: torch.Tensor,
    final_states: torch.Tensor,
    translator: Translator | None,
    device: torch.device,
    batch_size: int,
) -> tuple[float, float]:
    """Mean KL to the final layer, and how often the top word is the same (in %)."""
    kl, same = 0.0, 0
    for start in range(0, len(states), batch_size):
        h = states[start : start + batch_size].to(device).float()
        target = _final_log_probs(readout, final_states[start : start + batch_size].to(device))
        log_p = readout.logits(translator(h) if translator else h).log_softmax(-1)
        kl += float(_kl(target, log_p).sum())
        same += int((log_p.argmax(-1) == target.argmax(-1)).sum())
    return kl / len(states), 100 * same / len(states)


def train_tuned_lens(
    model_info: LoadedModelInfo,
    readout: Readout,
    calib_states: torch.Tensor,
    val_states: torch.Tensor,
    settings: TunedLensSettings,
    show_progress: bool = True,
) -> tuple[TunedLens, pd.DataFrame]:
    """Train one translator per layer and keep the version with the best validation KL."""
    device = model_info.device
    torch.manual_seed(settings.seed)
    lens = TunedLens(model_info.n_layers, model_info.d_model, settings.rank, settings.name)
    rng = np.random.default_rng(settings.seed)
    n_tokens = calib_states.shape[1]
    steps = settings.epochs * math.ceil(n_tokens / settings.batch_size)
    rows = []

    def validate(layer: int, candidate: Translator | None) -> tuple[float, float]:
        return _score(readout, val_states[layer], val_states[-1], candidate, device, settings.batch_size)

    layers = tqdm(range(model_info.n_layers - 1), desc=settings.name, disable=not show_progress)
    for layer in layers:
        translator = lens.translators[layer].to(device)

        plain_kl, plain_same = validate(layer, None)
        best_kl, best_same = plain_kl, plain_same
        best_weights = {k: v.detach().clone() for k, v in translator.state_dict().items()}
        optimizer = torch.optim.AdamW(
            translator.parameters(), lr=settings.lr, weight_decay=settings.weight_decay
        )
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)

        for _ in range(settings.epochs):
            order = torch.from_numpy(rng.permutation(n_tokens))
            for picked in order.split(settings.batch_size):
                target = _final_log_probs(readout, calib_states[-1, picked].to(device))
                h = calib_states[layer, picked].to(device).float()
                loss = _kl(target, readout.logits(translator(h)).log_softmax(-1)).mean()
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(translator.parameters(), max_norm=1.0)
                optimizer.step()
                schedule.step()
            kl, same = validate(layer, translator)
            if kl < best_kl:
                best_kl, best_same = kl, same
                best_weights = {k: v.detach().clone() for k, v in translator.state_dict().items()}

        translator.load_state_dict(best_weights)
        rows.append(
            {
                "lens": settings.name,
                "layer": layer,
                "layer_type": model_info.layer_types[layer],
                "val_kl_plain": plain_kl,
                "val_kl": best_kl,
                "val_same_top_word_plain": plain_same,
                "val_same_top_word": best_same,
            }
        )
    return lens.eval().requires_grad_(False), pd.DataFrame(rows)


def get_tuned_lens(
    model_info: LoadedModelInfo,
    readout: Readout,
    all_puzzles: list[ParsedPuzzle],
    eval_puzzles: list[ParsedPuzzle],
    settings: TunedLensSettings,
    run: RunFolder,
    show_progress: bool = True,
) -> tuple[TunedLens, pd.DataFrame]:
    """Reuse a saved lens if it still fits this run, else train and save a new one.

    A saved lens is reused only if the model and all settings are the same AND none
    of its training puzzles is evaluated now. Without the second check, changing the
    evaluation sample would silently test the lens on puzzles it was trained on.
    """
    file_name = f"tuned_lens_rank_{settings.rank}.pt"
    wanted = {"model": [model_info.model_id, model_info.revision], "settings": asdict(settings)}
    saved_path = run.find(file_name)
    if saved_path is not None:
        lens, info = TunedLens.load(saved_path)
        used = set(info["calib_ids"]) | set(info["val_ids"])
        if info["wanted"] == wanted and not used & {puzzle.id for puzzle in eval_puzzles}:
            print(f"Reusing {saved_path}")
            return lens.to(model_info.device).requires_grad_(False), pd.DataFrame(info["scores"])
        print(f"{saved_path} was made for another run; training a new lens.")

    calib, val = split_calibration_puzzles(
        all_puzzles, eval_puzzles, settings.n_calib, settings.n_val, seed=settings.seed
    )
    states = [
        collect_calibration_states(
            model_info, group, settings.tokens_per_prompt, seed=settings.seed + i, show_progress=show_progress
        )
        for i, group in enumerate((calib, val))
    ]
    lens, scores = train_tuned_lens(model_info, readout, *states, settings, show_progress)
    lens.save(
        run.local / file_name,
        wanted=wanted,
        calib_ids=[p.id for p in calib],
        val_ids=[p.id for p in val],
        scores=scores.to_dict(orient="records"),
    )
    run.keep(run.local / file_name)
    return lens, scores
