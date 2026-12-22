"""Experiment 01: from puzzles to tables, scores and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from fakes import PlantedModel, truth

from src.lenses import PlainLens, Readout
from src.logit_lens import (
    auc_by_depth,
    auc_by_layer,
    check_prompt_and_readout,
    gap_by_layer,
    layer_contributions,
    pick_diverse,
    run_answer_lens,
    run_token_grid,
    target_labels,
)
from src.model_utils import wrap_existing_model
from src.part_data import puzzles_to_dataframe, sample_stratified
from src.stats_utils import best_layer_test
from src.viz_common import cell_text
from src.viz_logit_lens import (
    plot_answers,
    plot_condition_curves,
    plot_dataset_overview,
    plot_depth_by_layer,
    plot_layer_contributions,
    plot_layer_curves,
    plot_token_grids,
)


@pytest.fixture(scope="module")
def sample(all_puzzles):
    return sample_stratified(
        all_puzzles,
        n_chains_per_depth=4,
        chain_depths=range(4, 12),
        n_stars_per_bin_label=6,
        max_star_depth=16,
    )


@pytest.fixture(scope="module")
def solved(tokenizer, yes_no, sample):
    """A fake model that knows the correct answer from layer 5 on, under a big shared swing."""

    def thought(puzzle, layer):
        swing = 5.0 * np.sin(np.pi * layer / 11)  # moves all puzzles together, like real layers do
        return swing + (truth(0 if puzzle.binary_label == "yes" else 1) if layer >= 5 else 0.0)

    info = wrap_existing_model(PlantedModel(tokenizer, thought), tokenizer, "planted")
    return info, *run_answer_lens(info, Readout(info), sample, yes_no, PlainLens(), show_progress=False)


def test_tables_have_one_row_per_puzzle_and_layer(solved, sample):
    info, per_layer, summary = solved
    assert len(summary) == len(sample)
    assert len(per_layer) == len(sample) * info.n_layers
    assert not per_layer.isna().any().any()
    last = per_layer[per_layer["layer"] == info.n_layers - 1]
    np.testing.assert_allclose(last["kl_to_final"], 0, atol=1e-6)


def test_scores_find_the_planted_layer_despite_the_shared_swing(solved):
    _, per_layer, summary = solved
    scores = auc_by_layer(per_layer, summary, "correct answer", n_boot=50).set_index("layer")["auc"]
    assert scores.loc[5:].min() > 0.95
    assert scores.loc[:4].max() < 0.75
    # The sign of the gap, the measure used before, is useless here: it follows the swing.
    gaps = gap_by_layer(per_layer, summary)
    correct = target_labels(summary, "correct answer") == 1
    sign_accuracy = ((gaps.to_numpy() > 0) == correct[:, None]).mean(axis=0)
    assert sign_accuracy[8] < 0.7 and scores[8] > 0.95

    test = best_layer_test(gaps.to_numpy(), correct, groups=summary["shape"], n_perm=100)
    assert test["best_column"] >= 5 and test["p_value"] < 0.02


def test_contributions_separate_shift_from_information(solved):
    _, per_layer, summary = solved
    table = layer_contributions(per_layer, summary, n_boot=50).set_index("layer")
    assert table["auc_gain"].idxmax() == 5
    assert table["shared_shift"].abs().loc[7:].max() > 1  # big shifts later on ...
    assert table["auc_gain"].abs().loc[7:].max() < 0.05  # ... that carry no information


@pytest.mark.filterwarnings("error")
def test_a_model_that_always_says_the_same_word_is_no_problem(solved, tmp_path):
    info, per_layer, summary = solved
    summary = summary.assign(final_pred="no", final_pred_int=0)
    assert auc_by_layer(per_layer, summary, "own answer", n_boot=10)["auc"].isna().all()
    table = layer_contributions(per_layer, summary, n_boot=10)
    assert table["auc_gain"].isna().all()
    for figure in (
        plot_answers(summary, "stubborn"),
        plot_layer_curves(per_layer, summary, info.full_attn_layers),
        plot_depth_by_layer(per_layer, summary),
        plot_layer_contributions(table),
    ):
        figure.savefig(tmp_path / "figure.png")
        plt.close(figure)


def test_depth_bins_with_too_few_puzzles_stay_empty(solved):
    _, per_layer, summary = solved
    enough = auc_by_depth(per_layer, summary, "correct answer", min_per_class=5)
    none = auc_by_depth(per_layer, summary, "correct answer", min_per_class=10_000)
    assert enough.notna().any().any() and none.isna().all().all()


def test_check_uses_diverse_puzzles_and_flags_cut_replies(tiny_qwen, yes_no, sample):
    picked = pick_diverse(sample, 6)
    assert {p.binary_label for p in picked} == {"yes", "no"}
    assert max(p.depth for p in picked) - min(p.depth for p in picked) >= 5
    table = check_prompt_and_readout(tiny_qwen, Readout(tiny_qwen), picked[:2], yes_no, max_new_tokens=3)
    assert set(table["free_answer"]) <= {"yes", "no", "none", "cut off"}
    assert table["readout_error"].max() < 0.05


def test_figures_are_drawn(solved, sample, yes_no, tmp_path):
    info, per_layer, summary = solved
    full = info.full_attn_layers
    grid = run_token_grid(info, Readout(info), sample[0], yes_no, last_n_tokens=10)
    assert grid.gap.shape == (info.n_layers, 10) and grid.prompt_tokens[-1] == ":"
    assert grid.final_answer == summary["final_pred"].iloc[0]
    figures = [
        plot_dataset_overview(sample, puzzles_to_dataframe(sample)),
        plot_answers(summary, "planted"),
        plot_layer_curves(per_layer, summary, full),
        plot_depth_by_layer(per_layer, summary),
        plot_layer_contributions(layer_contributions(per_layer, summary, n_boot=20)),
        plot_condition_curves(per_layer, summary, full),
        plot_token_grids([grid, grid], full),
    ]
    for i, figure in enumerate(figures):
        figure.savefig(tmp_path / f"{i}.png")
        assert (tmp_path / f"{i}.png").stat().st_size > 10_000
        plt.close(figure)


def test_cells_show_tokens_readably():
    assert cell_text("\n\n") == "⏎⏎"
    assert cell_text(" ") == "␣"
    assert cell_text(" believable") == "believa…"
    assert cell_text("मानव") == "[Devanagari]"
    assert cell_text("$x$") == r"\$x\$"
