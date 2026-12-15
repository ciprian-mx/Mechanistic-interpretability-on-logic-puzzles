"""NNsight-based Logit Lens engine and statistical diagnostics for PART puzzles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from tqdm.auto import tqdm

from .model_utils import LoadedModelInfo, get_backbone_components
from .part_data import ParsedPuzzle
from .prompts import YesNoTokens, format_binary_chat_prompt


def _unwrap_saved(obj: Any) -> torch.Tensor:
    """Extract a concrete Tensor from an NNsight saved proxy (v0.4 and v0.5+)."""
    if hasattr(obj, "value"):
        obj = obj.value
    if isinstance(obj, tuple):
        obj = obj[0]
    if not isinstance(obj, torch.Tensor):
        raise TypeError(f"Expected Tensor from saved layer output, got {type(obj).__name__}")
    return obj


def _get_input_device(hf_model: Any) -> torch.device:
    """Return the device where input_ids should be placed."""
    try:
        return next(hf_model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _extract_hidden_states_nnsight(
    model_info: LoadedModelInfo,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    positions: Optional[slice] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run one no-grad NNsight forward pass and return stacked residual states.

    Args:
        model_info: Loaded model + NNsight wrapper.
        input_ids: Shape ``[1, seq_len]``.
        attention_mask: Shape ``[1, seq_len]``.
        positions: Slice along sequence dimension (default ``slice(-1, None)``
            for the single answer position).

    Returns:
        hidden_stack: Tensor of shape ``[n_layers + 1, n_pos, d_model]``
            containing ``[embed_tokens, layer_0, ..., layer_{L-1}]``.
        model_final_logits: Model's own final-layer logits at ``positions``,
            shape ``[n_pos, vocab_size]``, used to verify exact Logit Lens parity.
    """
    if positions is None:
        positions = slice(-1, None)

    nn_model = model_info.nn_model
    n_layers = model_info.n_layers

    layer_saved: list[Any] = []
    with torch.no_grad():
        with nn_model.trace(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ):
            embed_tokens, layers, _, _ = get_backbone_components(
                nn_model, model_info.backbone_path
            )
            emb_raw = embed_tokens.output
            emb_t = emb_raw[0] if isinstance(emb_raw, tuple) else emb_raw
            emb_saved = emb_t[0, positions, :].save()
            for i in range(n_layers):
                l_raw = layers[i].output
                l_t = l_raw[0] if isinstance(l_raw, tuple) else l_raw
                layer_saved.append(l_t[0, positions, :].save())
            out_raw = nn_model.output
            out_logits = out_raw.logits if hasattr(out_raw, "logits") else out_raw
            model_out_saved = out_logits[0, positions, :].save()

    emb_tensor = _unwrap_saved(emb_saved)
    target_device = emb_tensor.device
    states = [emb_tensor]
    for raw in layer_saved:
        h = _unwrap_saved(raw).to(target_device)
        states.append(h)

    hidden_stack = torch.stack(states, dim=0)  # [L+1, n_pos, d_model]
    final_logits = _unwrap_saved(model_out_saved)
    return hidden_stack, final_logits


def _project_through_lens(
    model_info: LoadedModelInfo,
    hidden_stack: torch.Tensor,
) -> torch.Tensor:
    """Apply the model's exact final norm (e.g. centered Qwen3_5RMSNorm) + lm_head."""
    _, _, final_norm, lm_head = get_backbone_components(
        model_info.hf_model, model_info.backbone_path
    )
    norm_param = next(final_norm.parameters())
    head_param = next(lm_head.parameters())

    with torch.no_grad():
        h_norm = final_norm(hidden_stack.to(device=norm_param.device, dtype=norm_param.dtype))
        logits = lm_head(h_norm.to(device=head_param.device, dtype=head_param.dtype))
    return logits.float()  # float32 for numerically stable softmax / KL / entropy


def run_prefill_sanity_check(
    model_info: LoadedModelInfo,
    puzzles: list[ParsedPuzzle],
    yes_no_tokens: YesNoTokens,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    max_new_tokens: int = 16,
    n_examples: int = 5,
) -> pd.DataFrame:
    """Compare unprefilled greedy generation vs. prefilled next-token Logit Lens.

    Verifies two critical things before a full sweep:
      1. Applying ``final_norm + lm_head`` to the last layer reproduces the
         model's actual forward-pass logits (``max_abs_err ≈ 0``).
      2. Prefilling ``"Answer:"`` places substantial probability mass on the
         resolved ``yes`` / ``no`` tokens and matches unprefilled generation.
    """
    tokenizer = model_info.tokenizer
    hf_model = model_info.hf_model
    device = _get_input_device(hf_model)
    rows: list[dict[str, Any]] = []

    for puzzle in puzzles[:n_examples]:
        # 1. Unprefilled greedy generation
        prompt_raw = format_binary_chat_prompt(
            tokenizer,
            puzzle.binary_prompt,
            enable_thinking=enable_thinking,
            assistant_prefill="",
        )
        enc_raw = {k: v.to(device) for k, v in tokenizer(prompt_raw, return_tensors="pt").items()}
        with torch.no_grad():
            gen_ids = hf_model.generate(
                **enc_raw,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_text = tokenizer.decode(
            gen_ids[0, enc_raw["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).strip()

        # 2. Prefilled single forward pass + Logit Lens parity check
        prompt_pre = format_binary_chat_prompt(
            tokenizer,
            puzzle.binary_prompt,
            enable_thinking=enable_thinking,
            assistant_prefill=assistant_prefill,
        )
        enc_pre = {k: v.to(device) for k, v in tokenizer(prompt_pre, return_tensors="pt").items()}
        hidden_stack, model_final_logits = _extract_hidden_states_nnsight(
            model_info,
            enc_pre["input_ids"],
            enc_pre["attention_mask"],
            positions=slice(-1, None),
        )
        lens_logits = _project_through_lens(model_info, hidden_stack)[:, 0, :]  # [L+1, V]
        final_lens = lens_logits[-1]
        max_abs_err = float(
            (final_lens - model_final_logits[0].float().to(final_lens.device)).abs().max().item()
        )

        probs = F.softmax(final_lens, dim=-1)
        top5_probs, top5_ids = torch.topk(probs, k=min(5, probs.shape[-1]))
        top5_str = ", ".join(
            f"{tokenizer.decode([int(tid)])!r}:{float(p):.2f}"
            for tid, p in zip(top5_ids.tolist(), top5_probs.tolist())
        )

        logit_yes = float(final_lens[yes_no_tokens.yes_primary_id].item())
        logit_no = float(final_lens[yes_no_tokens.no_primary_id].item())
        p_yes = float(probs[yes_no_tokens.yes_primary_id].item())
        p_no = float(probs[yes_no_tokens.no_primary_id].item())

        rows.append(
            {
                "id": puzzle.id,
                "shape": puzzle.shape,
                "depth": puzzle.depth,
                "true_label": puzzle.binary_label,
                "unprefilled_gen": gen_text,
                "prefilled_pred": "yes" if (logit_yes - logit_no) >= 0 else "no",
                "logit_diff": round(logit_yes - logit_no, 3),
                "p_yes_plus_p_no": round(p_yes + p_no, 4),
                "top5_next_tokens": top5_str,
                "lens_parity_max_err": round(max_abs_err, 5),
            }
        )

    return pd.DataFrame(rows)


def _compute_emergence_metrics(
    layer_logit_diffs: np.ndarray,
    layer_signed_margins: np.ndarray,
    final_pred_yes: bool,
    true_yes: bool,
    confidence_threshold: float = 1.0,
) -> dict[str, Any]:
    """Compute emergence layer, flip count, and peak-layer stats over layers 0..L-1."""
    n_layers = len(layer_logit_diffs)
    preds_yes = layer_logit_diffs >= 0.0
    correct_arr = preds_yes == true_yes

    # Earliest layer from which prediction stays equal to final prediction to the end
    emergence_layer = n_layers - 1
    for l in range(n_layers):
        if np.all(preds_yes[l:] == final_pred_yes):
            emergence_layer = l
            break

    # Earliest layer from which prediction stays CORRECT to the end (NaN if final wrong)
    truth_emergence_layer: float = float("nan")
    if final_pred_yes == true_yes:
        for l in range(n_layers):
            if np.all(correct_arr[l:]):
                truth_emergence_layer = float(l)
                break

    # Earliest layer where prediction matches final AND |logit_diff| >= threshold to the end
    confident_emergence_layer: float = float("nan")
    for l in range(n_layers):
        if np.all(preds_yes[l:] == final_pred_yes) and np.all(
            np.abs(layer_logit_diffs[l:]) >= confidence_threshold
        ):
            confident_emergence_layer = float(l)
            break

    n_flips = int(np.sum(preds_yes[1:] != preds_yes[:-1]))
    peak_idx = int(np.argmax(layer_signed_margins))
    peak_margin = float(layer_signed_margins[peak_idx])
    lost_correct = bool((final_pred_yes != true_yes) and (peak_margin > 0.5))

    return {
        "emergence_layer": int(emergence_layer),
        "truth_emergence_layer": truth_emergence_layer,
        "confident_emergence_layer": confident_emergence_layer,
        "n_flips": n_flips,
        "peak_correct_layer": peak_idx,
        "peak_signed_margin": peak_margin,
        "lost_correct_answer": lost_correct,
    }


def run_answer_logit_lens(
    model_info: LoadedModelInfo,
    puzzles: list[ParsedPuzzle],
    yes_no_tokens: YesNoTokens,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    system_prompt: Optional[str] = None,
    show_progress: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run Logit Lens at the answer position across all puzzles and all layers.

    Returns:
        per_layer_df: One row per ``(puzzle, layer)`` for ``layer in [-1, 0..L-1]``.
        summary_df: One row per puzzle with final behavioral metrics, emergence
            layers, flip counts, and full puzzle metadata.
    """
    tokenizer = model_info.tokenizer
    device = _get_input_device(model_info.hf_model)
    n_layers = model_info.n_layers
    layer_types_full = ["embedding"] + list(model_info.layer_types)

    yes_id = yes_no_tokens.yes_primary_id
    no_id = yes_no_tokens.no_primary_id
    yes_var_ids = torch.tensor(yes_no_tokens.yes_variant_ids, dtype=torch.long)
    no_var_ids = torch.tensor(yes_no_tokens.no_variant_ids, dtype=torch.long)

    per_layer_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    iterator = tqdm(puzzles, desc="Logit Lens", disable=not show_progress)
    for puzzle in iterator:
        prompt_text = format_binary_chat_prompt(
            tokenizer,
            puzzle.binary_prompt,
            enable_thinking=enable_thinking,
            assistant_prefill=assistant_prefill,
            system_prompt=system_prompt,
        )
        encoded = tokenizer(prompt_text, return_tensors="pt")
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        n_tokens = int(input_ids.shape[1])

        hidden_stack, _ = _extract_hidden_states_nnsight(
            model_info, input_ids, attention_mask, positions=slice(-1, None)
        )
        logits = _project_through_lens(model_info, hidden_stack)[:, 0, :]  # [L+1, V]

        log_probs = F.log_softmax(logits, dim=-1)
        probs = log_probs.exp()
        final_probs = probs[-1]
        final_log_probs = log_probs[-1]

        # Full-vocab entropy and KL(p_final || p_layer)
        entropies = -(probs * log_probs).sum(dim=-1).cpu().numpy()
        kl_to_final = (
            (final_probs.unsqueeze(0) * (final_log_probs.unsqueeze(0) - log_probs))
            .sum(dim=-1)
            .clamp(min=0.0)
            .cpu()
            .numpy()
        )

        # Primary yes/no logits and probabilities
        logit_yes_arr = logits[:, yes_id].cpu().numpy()
        logit_no_arr = logits[:, no_id].cpu().numpy()
        logit_diff_arr = logit_yes_arr - logit_no_arr

        # Aggregated yes/no variants (log-sum-exp)
        y_idx = yes_var_ids.to(logits.device)
        n_idx = no_var_ids.to(logits.device)
        logit_yes_agg = torch.logsumexp(logits.index_select(-1, y_idx), dim=-1).cpu().numpy()
        logit_no_agg = torch.logsumexp(logits.index_select(-1, n_idx), dim=-1).cpu().numpy()
        logit_diff_agg_arr = logit_yes_agg - logit_no_agg

        p_yes_arr = probs[:, yes_id].cpu().numpy()
        p_no_arr = probs[:, no_id].cpu().numpy()
        p_answer_mass_arr = (
            probs.index_select(-1, y_idx).sum(dim=-1)
            + probs.index_select(-1, n_idx).sum(dim=-1)
        ).cpu().numpy()
        p_yes_rel_arr = 1.0 / (1.0 + np.exp(-np.clip(logit_diff_arr, -40.0, 40.0)))

        top1_probs, top1_ids = probs.max(dim=-1)
        top1_probs_np = top1_probs.cpu().numpy()
        top1_ids_np = top1_ids.cpu().numpy()

        true_yes = puzzle.binary_label == "yes"
        sign = 1.0 if true_yes else -1.0
        signed_margin_arr = sign * logit_diff_arr
        signed_margin_agg_arr = sign * logit_diff_agg_arr

        # Per-layer rows (layer = -1 for embed, 0..n_layers-1 for decoder layers)
        for idx in range(n_layers + 1):
            layer_num = idx - 1
            layer_label = "emb" if layer_num == -1 else f"L{layer_num}"
            pred_bin = "yes" if logit_diff_arr[idx] >= 0.0 else "no"
            delta_ld = float("nan") if idx == 0 else float(logit_diff_arr[idx] - logit_diff_arr[idx - 1])
            delta_sm = float("nan") if idx == 0 else float(signed_margin_arr[idx] - signed_margin_arr[idx - 1])
            top1_tok = tokenizer.decode([int(top1_ids_np[idx])])

            per_layer_rows.append(
                {
                    "id": puzzle.id,
                    "shape": puzzle.shape,
                    "depth": puzzle.depth,
                    "depth_bin": puzzle.depth_bin,
                    "binary_label": puzzle.binary_label,
                    "is_ordered": puzzle.is_ordered,
                    "has_irrelevant": puzzle.has_irrelevant,
                    "chain_node_parity": puzzle.chain_node_parity,
                    "layer": layer_num,
                    "layer_label": layer_label,
                    "layer_type": layer_types_full[idx],
                    "logit_yes": float(logit_yes_arr[idx]),
                    "logit_no": float(logit_no_arr[idx]),
                    "logit_diff": float(logit_diff_arr[idx]),
                    "logit_diff_agg": float(logit_diff_agg_arr[idx]),
                    "signed_margin": float(signed_margin_arr[idx]),
                    "signed_margin_agg": float(signed_margin_agg_arr[idx]),
                    "delta_logit_diff": delta_ld,
                    "delta_signed_margin": delta_sm,
                    "p_yes": float(p_yes_arr[idx]),
                    "p_no": float(p_no_arr[idx]),
                    "p_answer_mass": float(p_answer_mass_arr[idx]),
                    "p_yes_rel": float(p_yes_rel_arr[idx]),
                    "p_true_rel": float(p_yes_rel_arr[idx] if true_yes else 1.0 - p_yes_rel_arr[idx]),
                    "entropy": float(entropies[idx]),
                    "kl_to_final": float(kl_to_final[idx]),
                    "top1_token_id": int(top1_ids_np[idx]),
                    "top1_token": top1_tok,
                    "top1_prob": float(top1_probs_np[idx]),
                    "pred_binary": pred_bin,
                    "correct": int(pred_bin == puzzle.binary_label),
                }
            )

        # Decoder-layer slice (exclude embedding at idx 0) for emergence metrics
        dec_ld = logit_diff_arr[1:]
        dec_sm = signed_margin_arr[1:]
        final_pred_yes = bool(dec_ld[-1] >= 0.0)
        final_pred = "yes" if final_pred_yes else "no"
        final_correct = int(final_pred_yes == true_yes)

        if true_yes and final_pred_yes:
            quadrant = "TP (True YES -> Pred YES)"
        elif (not true_yes) and (not final_pred_yes):
            quadrant = "TN (True NO -> Pred NO)"
        elif (not true_yes) and final_pred_yes:
            quadrant = "FP (True NO -> Pred YES)"
        else:
            quadrant = "FN (True YES -> Pred NO)"

        em = _compute_emergence_metrics(
            layer_logit_diffs=dec_ld,
            layer_signed_margins=dec_sm,
            final_pred_yes=final_pred_yes,
            true_yes=true_yes,
        )

        summary_rows.append(
            {
                "id": puzzle.id,
                "binary_label": puzzle.binary_label,
                "label_int": int(true_yes),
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
                "n_tokens": n_tokens,
                "final_pred": final_pred,
                "final_pred_int": int(final_pred_yes),
                "final_correct": final_correct,
                "outcome_quadrant": quadrant,
                "final_logit_diff": float(dec_ld[-1]),
                "final_logit_diff_agg": float(logit_diff_agg_arr[-1]),
                "final_signed_margin": float(dec_sm[-1]),
                "final_p_yes_rel": float(p_yes_rel_arr[-1]),
                "final_p_answer_mass": float(p_answer_mass_arr[-1]),
                "final_top1_token": tokenizer.decode([int(top1_ids_np[-1])]),
                "final_top1_prob": float(top1_probs_np[-1]),
                **em,
            }
        )

    per_layer_df = pd.DataFrame(per_layer_rows)
    summary_df = pd.DataFrame(summary_rows)
    return per_layer_df, summary_df


@dataclass
class FullSequenceLogitLens:
    """2D (layers x tokens) Logit Lens output for a single showcase puzzle."""

    puzzle: ParsedPuzzle
    input_tokens: list[str]
    layer_labels: list[str]
    layer_types: list[str]
    top1_tokens: list[list[str]]  # [n_layers+1][n_window_tokens]
    top1_probs: np.ndarray        # [n_layers+1, n_window_tokens]
    logit_diff: np.ndarray        # [n_layers+1, n_window_tokens]
    p_yes_rel: np.ndarray         # [n_layers+1, n_window_tokens]
    final_pred: str
    final_correct: bool


def run_token_by_layer_logit_lens(
    model_info: LoadedModelInfo,
    puzzle: ParsedPuzzle,
    yes_no_tokens: YesNoTokens,
    enable_thinking: bool = False,
    assistant_prefill: str = "Answer:",
    last_n_tokens: int = 24,
) -> FullSequenceLogitLens:
    """Compute a 2D (layers x last_n_tokens) Logit Lens grid for visual inspection."""
    tokenizer = model_info.tokenizer
    device = _get_input_device(model_info.hf_model)

    prompt_text = format_binary_chat_prompt(
        tokenizer,
        puzzle.binary_prompt,
        enable_thinking=enable_thinking,
        assistant_prefill=assistant_prefill,
    )
    encoded = tokenizer(prompt_text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)
    seq_len = int(input_ids.shape[1])
    start = max(0, seq_len - last_n_tokens)
    pos_slice = slice(start, seq_len)

    hidden_stack, _ = _extract_hidden_states_nnsight(
        model_info, input_ids, attention_mask, positions=pos_slice
    )
    logits = _project_through_lens(model_info, hidden_stack)  # [L+1, W, V]
    probs = F.softmax(logits, dim=-1)

    top1_p, top1_i = probs.max(dim=-1)
    top1_probs_np = top1_p.cpu().numpy()
    top1_ids_np = top1_i.cpu().numpy()

    logit_diff_np = (
        logits[:, :, yes_no_tokens.yes_primary_id]
        - logits[:, :, yes_no_tokens.no_primary_id]
    ).cpu().numpy()
    p_yes_rel_np = 1.0 / (1.0 + np.exp(-np.clip(logit_diff_np, -40.0, 40.0)))

    window_ids = input_ids[0, start:seq_len].tolist()
    input_tokens = [tokenizer.decode([tid]).replace("\n", "\\n") for tid in window_ids]

    top1_tokens = [
        [tokenizer.decode([int(tid)]).replace("\n", "\\n") for tid in row]
        for row in top1_ids_np
    ]
    layer_labels = ["emb"] + [f"L{i}" for i in range(model_info.n_layers)]
    layer_types = ["embedding"] + list(model_info.layer_types)

    final_pred = "yes" if logit_diff_np[-1, -1] >= 0.0 else "no"
    return FullSequenceLogitLens(
        puzzle=puzzle,
        input_tokens=input_tokens,
        layer_labels=layer_labels,
        layer_types=layer_types,
        top1_tokens=top1_tokens,
        top1_probs=top1_probs_np,
        logit_diff=logit_diff_np,
        p_yes_rel=p_yes_rel_np,
        final_pred=final_pred,
        final_correct=(final_pred == puzzle.binary_label),
    )


def bootstrap_ci(
    values: np.ndarray | list[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return ``(point_estimate, ci_low, ci_high)`` via percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(stat_fn(arr))
    if len(arr) == 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    samples = np.apply_along_axis(stat_fn, 1, arr[indices])
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(samples, [alpha, 1.0 - alpha])
    return est, float(lo), float(hi)


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Binary macro-F1 (official PART Task 1 metric)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    f1s: list[float] = []
    for cls in (0, 1):
        tp = int(np.sum((y_true == cls) & (y_pred == cls)))
        fp = int(np.sum((y_true != cls) & (y_pred == cls)))
        fn = int(np.sum((y_true == cls) & (y_pred != cls)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def compute_depth_emergence_stats(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Test core hypothesis: Spearman correlation between graph depth and emergence layer."""
    rows: list[dict[str, Any]] = []
    subsets = [
        ("All puzzles", summary_df),
        ("Chains only", summary_df[summary_df["shape"] == "chain"]),
        ("Star trees only", summary_df[summary_df["shape"] == "star_tree"]),
        ("Correct puzzles only", summary_df[summary_df["final_correct"] == 1]),
        (
            "Correct chains only",
            summary_df[(summary_df["shape"] == "chain") & (summary_df["final_correct"] == 1)],
        ),
    ]
    for name, sub in subsets:
        for col in ("emergence_layer", "truth_emergence_layer"):
            valid = sub[["depth", col]].dropna()
            n = len(valid)
            if n < 5 or valid["depth"].nunique() < 2 or valid[col].nunique() < 2:
                rho, pval = float("nan"), float("nan")
            else:
                res = stats.spearmanr(valid["depth"], valid[col])
                rho, pval = float(res.statistic), float(res.pvalue)
            rows.append(
                {
                    "subset": name,
                    "metric": col,
                    "n": n,
                    "spearman_rho": rho,
                    "p_value": pval,
                }
            )
    return pd.DataFrame(rows)


def compute_hybrid_layer_stats(per_layer_df: pd.DataFrame) -> dict[str, Any]:
    """Compare per-layer residual updates in Full-Attention vs. Linear-Attention layers."""
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    dec["abs_delta_ld"] = dec["delta_logit_diff"].abs()

    full_df = dec[dec["layer_type"].str.contains("full", case=False, na=False)]
    lin_df = dec[~dec["layer_type"].str.contains("full", case=False, na=False)]

    result: dict[str, Any] = {
        "has_both_types": (len(full_df) > 0 and len(lin_df) > 0),
        "n_full_layers": int(full_df["layer"].nunique()),
        "n_linear_layers": int(lin_df["layer"].nunique()),
        "full_mean_abs_delta": float(full_df["abs_delta_ld"].mean()) if len(full_df) else float("nan"),
        "linear_mean_abs_delta": float(lin_df["abs_delta_ld"].mean()) if len(lin_df) else float("nan"),
        "full_mean_signed_gain": float(full_df["delta_signed_margin"].mean()) if len(full_df) else float("nan"),
        "linear_mean_signed_gain": float(lin_df["delta_signed_margin"].mean()) if len(lin_df) else float("nan"),
        "mannwhitney_abs_delta_p": float("nan"),
        "mannwhitney_signed_gain_p": float("nan"),
    }

    if result["has_both_types"]:
        # Compare layer-level mean values (n_full vs n_linear) to avoid pseudo-replication across prompts
        layer_means = dec.groupby(["layer", "layer_type"], as_index=False).agg(
            mean_abs_delta=("abs_delta_ld", "mean"),
            mean_signed_gain=("delta_signed_margin", "mean"),
        )
        f_vals = layer_means[layer_means["layer_type"].str.contains("full", case=False)]
        l_vals = layer_means[~layer_means["layer_type"].str.contains("full", case=False)]
        if len(f_vals) >= 2 and len(l_vals) >= 2:
            result["mannwhitney_abs_delta_p"] = float(
                stats.mannwhitneyu(
                    f_vals["mean_abs_delta"], l_vals["mean_abs_delta"], alternative="two-sided"
                ).pvalue
            )
            result["mannwhitney_signed_gain_p"] = float(
                stats.mannwhitneyu(
                    f_vals["mean_signed_gain"], l_vals["mean_signed_gain"], alternative="two-sided"
                ).pvalue
            )

    return result
