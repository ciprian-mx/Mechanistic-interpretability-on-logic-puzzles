"""End-to-end verification tests for Experiment 01 (Logit Lens) pipeline.

Runs completely on CPU inside the local venv:
  1. Verifies parser + grounded-semantics solver achieve 100.0% exact match on
     all 3,000 labeled puzzles in data/train.jsonl.
  2. Verifies stratified sampling balances shapes, depths, parities, ordering,
     and distractors reproducibly.
  3. Builds a tiny hybrid (3:1 linear_attention / full_attention) PyTorch causal
     LM with centered RMSNorm (1 + weight) and tied lm_head, wraps it with
     NNsight, and verifies:
       - exact Logit Lens parity at the final layer (max_abs_err < 1e-4)
       - prefill sanity check
       - answer-position Logit Lens sweep & emergence/hybrid stats
       - 2D token x layer Logit Lens
       - rendering & saving all 8 figures without errors
  4. Validates notebooks/01_logit_lens.ipynb JSON structure and syntax of every
     code cell.
"""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import torch
import torch.nn as nn

matplotlib.use("Agg")  # Headless rendering for local verification

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.logit_lens import (
    compute_depth_emergence_stats,
    compute_hybrid_layer_stats,
    run_answer_logit_lens,
    run_prefill_sanity_check,
    run_token_by_layer_logit_lens,
)
from src.model_utils import wrap_existing_model
from src.part_data import load_part_jsonl, puzzles_to_dataframe, sample_stratified
from src.prompts import format_binary_chat_prompt, resolve_yes_no_tokens
from src.viz_logit_lens import (
    plot_behavioral_baseline,
    plot_condition_breakdowns,
    plot_dataset_overview,
    plot_depth_vs_layer_heatmap,
    plot_failure_autopsy,
    plot_hybrid_layer_contributions,
    plot_logit_lens_trajectories,
    plot_token_by_layer_grid,
)


class _CenteredRMSNorm(nn.Module):
    """Matches Qwen3_5RMSNorm centered (1 + weight) scaling."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.float().pow(2).mean(-1, keepdim=True)
        out = x.float() * torch.rsqrt(rms + self.eps) * (1.0 + self.weight.float())
        return out.type_as(x)


class _MockDecoderLayer(nn.Module):
    def __init__(self, d_model: int, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.norm = _CenteredRMSNorm(d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + 0.1 * torch.tanh(self.proj(self.norm(x)))


class _MockBackbone(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, layer_types: list[str]):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList(
            [_MockDecoderLayer(d_model, lt) for lt in layer_types]
        )
        self.norm = _CenteredRMSNorm(d_model)


class _MockHybridCausalLM(nn.Module):
    """Tiny 8-layer 3:1 hybrid causal LM mimicking Qwen3.5-4B module layout."""

    def __init__(self, vocab_size: int = 64, d_model: int = 32, n_layers: int = 8):
        super().__init__()
        layer_types = [
            "full_attention" if (i + 1) % 4 == 0 else "linear_attention"
            for i in range(n_layers)
        ]
        self.config = SimpleNamespace(
            hidden_size=d_model,
            vocab_size=vocab_size,
            layer_types=layer_types,
        )
        self.model = _MockBackbone(vocab_size, d_model, layer_types)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        # Tie weights just like Qwen3.5-4B
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, attention_mask=None, use_cache=False):
        h = self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            h = layer(h)
        h = self.model.norm(h)
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits)

    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **kwargs):
        out = input_ids
        for _ in range(max_new_tokens):
            logits = self.forward(out).logits[:, -1, :]
            nxt = logits.argmax(dim=-1, keepdim=True)
            out = torch.cat([out, nxt], dim=1)
        return out


class _MockTokenizer:
    """Minimal deterministic tokenizer with single-token yes/no variants."""

    def __init__(self):
        vocab = [
            "<eos>", "<unk>", " yes", " no", "Yes", "No", "yes", "no",
            " YES", " NO", " Yes", " No", "Answer:", "Witness", "says",
            "that", "is", "not", "Final", "question:", "can", "we", "believe",
            "?", "the", "defendant", "innocent", "guilty", "\n", ".",
        ]
        self.stoi = {tok: i for i, tok in enumerate(vocab)}
        self.itos = {i: tok for i, tok in enumerate(vocab)}
        self.eos_token_id = 0
        self.chat_template = "mock"

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    ):
        body = "\n".join(m["content"] for m in messages)
        think_stub = "<think>\n\n</think>\n\n" if not enable_thinking else "<think>\n"
        return f"{body}\n{think_stub}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text in self.stoi:
            return [self.stoi[text]]
        # Simple deterministic hash-based tokenization into vocab slots 13..63
        tokens = text.split()
        ids = []
        for tok in tokens:
            if tok in self.stoi:
                ids.append(self.stoi[tok])
            else:
                ids.append(13 + (sum(ord(c) for c in tok) % 45))
        return ids or [1]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for idx in ids:
            tok = self.itos.get(int(idx), f"t{int(idx)}")
            if skip_special_tokens and tok.startswith("<"):
                continue
            pieces.append(tok)
        return "".join(pieces)

    def __call__(self, text: str, return_tensors: str = "pt"):
        ids = self.encode(text)
        t = torch.tensor([ids], dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t)}


def test_train_dataset_parsing_and_solver():
    train_path = REPO_ROOT / "data" / "train.jsonl"
    puzzles = load_part_jsonl(train_path, verify_labels=True)
    assert len(puzzles) == 3000, f"Expected 3000 puzzles, got {len(puzzles)}"

    sampled = sample_stratified(
        puzzles,
        n_chains_per_depth=3,
        chain_depths=list(range(4, 14)),
        n_stars_per_bin_label=4,
        max_star_depth=24,
        seed=42,
    )
    df = puzzles_to_dataframe(sampled)
    assert len(sampled) >= 50
    assert set(df["shape"]) == {"chain", "star_tree"}
    assert set(df["binary_label"]) == {"yes", "no"}
    assert df["is_ordered"].nunique() == 2
    assert df["has_irrelevant"].nunique() == 2


def test_end_to_end_nnsight_logit_lens_and_visuals(tmp_path: Path):
    torch.manual_seed(0)
    train_path = REPO_ROOT / "data" / "train.jsonl"
    all_puzzles = load_part_jsonl(train_path, verify_labels=True, limit=300)
    puzzles = sample_stratified(
        all_puzzles,
        n_chains_per_depth=2,
        chain_depths=list(range(4, 12)),
        n_stars_per_bin_label=3,
        max_star_depth=16,
        seed=42,
    )
    assert len(puzzles) >= 20

    tokenizer = _MockTokenizer()
    hf_model = _MockHybridCausalLM(vocab_size=64, d_model=32, n_layers=32)
    model_info = wrap_existing_model(hf_model, tokenizer, model_id="mock-qwen3.5-hybrid")

    assert model_info.n_layers == 32
    assert model_info.full_attn_layers == [3, 7, 11, 15, 19, 23, 27, 31]
    assert len(model_info.linear_attn_layers) == 24

    yes_no = resolve_yes_no_tokens(tokenizer, assistant_prefill="Answer:")
    assert yes_no.yes_primary_str == " yes"
    assert yes_no.no_primary_str == " no"

    # Prompt formatting check
    rendered = format_binary_chat_prompt(
        tokenizer, puzzles[0].binary_prompt, enable_thinking=False, assistant_prefill="Answer:"
    )
    assert rendered.endswith("Answer:")
    assert "<think>\n\n</think>" in rendered

    # Sanity check + exact final-layer parity assertion
    sanity_df = run_prefill_sanity_check(
        model_info, puzzles[:3], yes_no, enable_thinking=False, n_examples=3
    )
    assert len(sanity_df) == 3
    assert sanity_df["lens_parity_max_err"].max() < 1e-4

    # Full answer-position Logit Lens
    per_layer_df, summary_df = run_answer_logit_lens(
        model_info, puzzles, yes_no, show_progress=False
    )
    assert len(summary_df) == len(puzzles)
    assert len(per_layer_df) == len(puzzles) * (model_info.n_layers + 1)

    depth_stats = compute_depth_emergence_stats(summary_df)
    assert len(depth_stats) == 10
    hybrid_stats = compute_hybrid_layer_stats(per_layer_df)
    assert hybrid_stats["has_both_types"] is True

    # 2D Token x Layer Logit Lens
    res_2d = run_token_by_layer_logit_lens(
        model_info, puzzles[0], yes_no, last_n_tokens=16
    )
    assert res_2d.logit_diff.shape[0] == model_info.n_layers + 1
    assert res_2d.logit_diff.shape[1] <= 16

    # Render all 8 figures to tmp_path and verify files are non-empty
    meta_df = puzzles_to_dataframe(puzzles)
    figs = [
        ("fig1.png", plot_dataset_overview(puzzles, meta_df, save_path=tmp_path / "fig1.png")),
        ("fig2.png", plot_behavioral_baseline(summary_df, model_info.model_id, save_path=tmp_path / "fig2.png")),
        ("fig3.png", plot_logit_lens_trajectories(per_layer_df, model_info.full_attn_layers, model_info.model_id, save_path=tmp_path / "fig3.png")),
        ("fig4.png", plot_depth_vs_layer_heatmap(per_layer_df, summary_df, model_info.full_attn_layers, model_info.model_id, save_path=tmp_path / "fig4.png")),
        ("fig5.png", plot_hybrid_layer_contributions(per_layer_df, model_info.full_attn_layers, hybrid_stats, model_info.model_id, save_path=tmp_path / "fig5.png")),
        ("fig6.png", plot_failure_autopsy(per_layer_df, summary_df, model_info.full_attn_layers, model_info.model_id, save_path=tmp_path / "fig6.png")),
        ("fig7.png", plot_condition_breakdowns(per_layer_df, model_info.full_attn_layers, model_info.model_id, save_path=tmp_path / "fig7.png")),
        ("fig8.png", plot_token_by_layer_grid(res_2d, model_info.full_attn_layers, layer_stride=1, save_path=tmp_path / "fig8.png")),
    ]
    import matplotlib.pyplot as plt

    for fname, fig in figs:
        fpath = tmp_path / fname
        assert fpath.exists() and fpath.stat().st_size > 5_000, f"Figure missing or tiny: {fpath}"
        plt.close(fig)


def test_real_hf_qwen3_5_classes_exact_parity():
    """Verify NNsight Logit Lens exact parity on actual HF Qwen3_5 model classes."""
    from transformers import (
        Qwen3_5Config,
        Qwen3_5ForCausalLM,
        Qwen3_5ForConditionalGeneration,
        Qwen3_5TextConfig,
    )
    from src.logit_lens import _extract_hidden_states_nnsight, _project_through_lens

    text_cfg = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        full_attention_interval=4,
        tie_word_embeddings=True,
    )
    ids = torch.randint(0, 128, (1, 10))
    mask = torch.ones_like(ids)

    # 1. Text-only CausalLM
    causal_model = Qwen3_5ForCausalLM(text_cfg)
    info_causal = wrap_existing_model(causal_model, None, "tiny-qwen35-causal")
    assert info_causal.backbone_path == "model"
    assert info_causal.full_attn_layers == [3]
    assert info_causal.linear_attn_layers == [0, 1, 2]
    h_c, f_c = _extract_hidden_states_nnsight(info_causal, ids, mask)
    l_c = _project_through_lens(info_causal, h_c)[:, 0, :]
    assert float((l_c[-1] - f_c[0].float()).abs().max().item()) < 1e-4

    # 2. Multimodal ConditionalGeneration (text forward path)
    mm_cfg = Qwen3_5Config(text_config=text_cfg.to_dict())
    mm_model = Qwen3_5ForConditionalGeneration(mm_cfg)
    info_mm = wrap_existing_model(mm_model, None, "tiny-qwen35-mm")
    assert info_mm.backbone_path == "model.language_model"
    assert info_mm.full_attn_layers == [3]
    assert info_mm.linear_attn_layers == [0, 1, 2]
    h_m, f_m = _extract_hidden_states_nnsight(info_mm, ids, mask)
    l_m = _project_through_lens(info_mm, h_m)[:, 0, :]
    assert float((l_m[-1] - f_m[0].float()).abs().max().item()) < 1e-4


def test_colab_notebook_is_valid_json_and_python():
    nb_path = REPO_ROOT / "notebooks" / "01_logit_lens.ipynb"
    assert nb_path.exists(), f"Notebook missing: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 12
    for cell in code_cells:
        src = "".join(cell["source"])
        ast.parse(src)


if __name__ == "__main__":
    import tempfile

    print("[1/4] Testing train.jsonl parsing & solver (3,000 items)...")
    test_train_dataset_parsing_and_solver()
    print("  PASS")
    print("[2/4] Testing end-to-end NNsight Logit Lens + 8 figures...")
    with tempfile.TemporaryDirectory() as td:
        test_end_to_end_nnsight_logit_lens_and_visuals(Path(td))
    print("  PASS")
    print("[3/4] Testing real HF Qwen3_5ForCausalLM & Qwen3_5ForConditionalGeneration parity...")
    test_real_hf_qwen3_5_classes_exact_parity()
    print("  PASS")
    print("[4/4] Testing notebooks/01_logit_lens.ipynb JSON & Python AST...")
    test_colab_notebook_is_valid_json_and_python()
    print("  PASS")
    print("ALL TESTS PASSED!")
