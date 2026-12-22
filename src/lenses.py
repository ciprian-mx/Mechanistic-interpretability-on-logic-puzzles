"""Lenses: read what the model would say if it stopped at an earlier layer.

Every lens works in two steps:
  1. ``transport`` moves a hidden state from layer ``l`` into the space of the last layer.
  2. ``Readout`` applies the model's own last step (final norm + unembedding).

They differ only in step 1:
  - PlainLens     does nothing (the classic logit lens).
  - JacobianLens  multiplies by a fixed matrix: how, on average, a change at layer ``l``
                  changes the last layer (Gurnee et al., 2026). It is fitted on ordinary
                  text, never on our puzzles or on the model's answers to them.
  - TunedLens     (``tuned_lens.py``) is trained to imitate the model's final output, so it
                  tells us when the final answer becomes predictable, not what a layer "thinks".
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import torch

from .model_utils import LoadedModelInfo, get_backbone_components


class Lens(Protocol):
    """Anything with a name and a ``transport`` method can be used as a lens."""

    name: str

    def transport(self, states: torch.Tensor, layer: int) -> torch.Tensor: ...


class Readout:
    """The model's own last step (final norm + unembedding), in float32.

    The model runs in bfloat16, where logits between 16 and 32 move in steps of
    0.125. The yes/no differences we study are of that size, so rounding would
    create ties. Computing this step in float32 removes them. It needs a float32
    copy of the unembedding matrix (about 2.5 GB for Qwen3.5-4B).
    """

    def __init__(self, model_info: LoadedModelInfo):
        _, _, self._final_norm, head = get_backbone_components(model_info.hf_model, model_info.backbone_path)
        if getattr(head, "bias", None) is not None:
            raise NotImplementedError("Readout expects an unembedding without bias.")
        self._unembed = head.weight.detach().float()

    def _normalised(self, states: torch.Tensor) -> torch.Tensor:
        return self._final_norm(states.to(self._unembed.device).float())

    def logits(self, states: torch.Tensor) -> torch.Tensor:
        """Logits for the whole vocabulary: ``[..., d_model] -> [..., vocab]``."""
        return self._normalised(states) @ self._unembed.T

    def word_logits(self, states: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
        """Logits for a few tokens only, which is much cheaper: ``[..., len(token_ids)]``."""
        return self._normalised(states) @ self._unembed[list(token_ids)].T


class PlainLens:
    """The classic logit lens: read the hidden state as it is."""

    name = "Plain"

    def transport(self, states: torch.Tensor, layer: int) -> torch.Tensor:
        return states.float()


class JacobianLens:
    """A pre-fitted Jacobian lens: ``J_l @ h`` before the usual readout.

    Reads the file format of https://github.com/anthropics/jacobian-lens and of
    the Hugging Face repo ``neuronpedia/jacobian-lens`` (J, J++ and R lenses).
    """

    def __init__(self, matrices: dict[int, torch.Tensor], name: str = "J", info: dict | None = None):
        self.name = name
        self.matrices = {int(layer): matrix for layer, matrix in matrices.items()}
        self.info = info or {}
        self.last_layer = max(self.matrices) + 1

    @classmethod
    def load(cls, path: str | Path, model_info: LoadedModelInfo, name: str = "J") -> JacobianLens:
        """Load a lens file and check that it belongs to this model."""
        content = torch.load(path, map_location=model_info.device, weights_only=True)
        if "J" not in content:
            raise ValueError(f"{path} is not a Jacobian lens file; it holds {sorted(content)}")
        lens = cls(content["J"], name=name, info={k: v for k, v in content.items() if k != "J"})

        wanted = list(range(model_info.n_layers - 1))
        if sorted(lens.matrices) != wanted:
            raise ValueError(f"{path} covers layers {sorted(lens.matrices)}, expected {wanted}")
        shape = tuple(lens.matrices[0].shape)
        if shape != (model_info.d_model, model_info.d_model):
            raise ValueError(f"{path} has matrices of shape {shape}, expected d_model={model_info.d_model}")
        capture_point = (lens.info.get("provenance") or {}).get("capture_point", "block_output")
        if capture_point != "block_output":
            raise ValueError(f"{path} reads {capture_point!r}; this repo collects layer outputs")
        return lens

    def transport(self, states: torch.Tensor, layer: int) -> torch.Tensor:
        if layer == self.last_layer:  # already in the space of the last layer
            return states.float()
        if layer not in self.matrices:
            raise ValueError(f"The {self.name} lens has no matrix for layer {layer}")
        matrix = self.matrices[layer].to(states.device).float()
        return states.float() @ matrix.T


def fetch_lens_file(filename: str, repo_id: str, revision: str | None = None) -> Path:
    """Return a local path: the file itself if it exists, else a download from the Hub."""
    if Path(filename).exists():
        return Path(filename)
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo_id, filename, revision=revision))


@torch.no_grad()
def read_words(
    states: torch.Tensor,
    lens: Lens,
    readout: Readout,
    token_ids: Sequence[int],
) -> torch.Tensor:
    """Read a few words at every layer.

    ``states`` comes from ``collect_states``: ``[n_layers + 1, ..., d_model]``.
    Returns ``[n_layers, ..., len(token_ids)]``; the embedding (index 0) is skipped.
    """
    return torch.stack(
        [
            readout.word_logits(lens.transport(states[layer + 1], layer), token_ids)
            for layer in range(states.shape[0] - 1)
        ]
    )


@torch.no_grad()
def read_vocabulary(states: torch.Tensor, lens: Lens, readout: Readout) -> torch.Tensor:
    """Read the whole vocabulary at every layer: ``[n_layers, ..., vocab]``."""
    return torch.stack(
        [readout.logits(lens.transport(states[layer + 1], layer)) for layer in range(states.shape[0] - 1)]
    )


def top_words(logits: torch.Tensor, tokenizer: Any, k: int = 5) -> list[str]:
    """The ``k`` most likely tokens of one logit vector, as text."""
    return [tokenizer.decode([int(i)]) for i in logits.topk(k).indices]
