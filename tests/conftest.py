"""Shared test data. Everything runs on a CPU, without any download."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import pytest
import torch

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from fakes import make_tokenizer  # noqa: E402

from src.model_utils import LoadedModelInfo, wrap_existing_model  # noqa: E402
from src.part_data import ParsedPuzzle, load_part_jsonl  # noqa: E402
from src.prompts import resolve_yes_no_tokens  # noqa: E402
from src.sweep_puzzles import REMARKS, SweepPrompt, build_depth_sweep, one_token_names  # noqa: E402


@pytest.fixture(scope="session")
def all_puzzles() -> list[ParsedPuzzle]:
    return load_part_jsonl(ROOT / "data" / "train.jsonl", verify_labels=True)


@pytest.fixture(scope="session")
def tokenizer(all_puzzles):
    remarks = [f" is {remark}" for remark in REMARKS]
    return make_tokenizer([*(puzzle.binary_prompt for puzzle in all_puzzles), *remarks])


@pytest.fixture(scope="session")
def yes_no(tokenizer):
    return resolve_yes_no_tokens(tokenizer)


@pytest.fixture(scope="session")
def sweep(all_puzzles, tokenizer) -> list[SweepPrompt]:
    return build_depth_sweep(
        names=one_token_names({n for p in all_puzzles for n in p.nodes}, tokenizer),
        claims=[p.claim for p in all_puzzles],
        attack_phrases=[p.attack_phrase for p in all_puzzles],
        n_families=20,
        seed=3,
    )


def tiny_qwen_config(vocab_size: int, n_layers: int = 8):
    from transformers import Qwen3_5TextConfig

    return Qwen3_5TextConfig(
        vocab_size=vocab_size,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=12,
        linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
        tie_word_embeddings=True,
        max_position_embeddings=4096,
    )


@pytest.fixture(scope="session")
def tiny_qwen(tokenizer) -> LoadedModelInfo:
    """The real Qwen3.5 classes with random weights, in bfloat16 like on Colab."""
    from transformers import Qwen3_5ForCausalLM

    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(tiny_qwen_config(len(tokenizer))).to(torch.bfloat16)
    return wrap_existing_model(model, tokenizer, "tiny-qwen3.5")
