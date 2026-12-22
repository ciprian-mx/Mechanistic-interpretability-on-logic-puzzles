"""Tuned lens: starts as the plain lens, improves, and never sees an evaluation puzzle."""

import numpy as np
import pytest
import torch
from fakes import PlantedModel, truth

from src.lenses import PlainLens, Readout
from src.logit_lens import run_answer_lens
from src.model_utils import wrap_existing_model
from src.run_io import RunFolder
from src.tuned_lens import (
    TunedLens,
    TunedLensSettings,
    collect_calibration_states,
    get_tuned_lens,
    split_calibration_puzzles,
)

FAST = dict(n_calib=10, n_val=5, tokens_per_prompt=12, epochs=3, batch_size=32, lr=1e-2)


@pytest.fixture(scope="module")
def rotated(tokenizer):
    """Until layer 6 the thoughts are stored in a rotated space that a plain lens cannot read."""
    model = PlantedModel(
        tokenizer,
        lambda puzzle, layer: 2 * truth(0 if puzzle.binary_label == "yes" else 1),
        n_layers=8,
        turn_at=6,
    )
    info = wrap_existing_model(model, tokenizer, "planted")
    return info, Readout(info)


@pytest.mark.parametrize("rank", [0, 4, None])
def test_untrained_lens_is_the_plain_lens(tiny_qwen, yes_no, all_puzzles, rank):
    lens = TunedLens(tiny_qwen.n_layers, tiny_qwen.d_model, rank)
    readout = Readout(tiny_qwen)
    plain, _ = run_answer_lens(tiny_qwen, readout, all_puzzles[:2], yes_no, PlainLens(), show_progress=False)
    tuned, _ = run_answer_lens(tiny_qwen, readout, all_puzzles[:2], yes_no, lens, show_progress=False)
    # The old test looked at the largest signed difference, so negative errors slipped through.
    difference = np.abs(plain["logit_diff"].to_numpy() - tuned["logit_diff"].to_numpy())
    assert difference.max() < 1e-4


def test_states_keep_the_models_own_number_format(tiny_qwen, all_puzzles):
    states = collect_calibration_states(tiny_qwen, all_puzzles[:2], tokens_per_prompt=9, show_progress=False)
    assert states.shape == (tiny_qwen.n_layers, 18, tiny_qwen.d_model)
    assert states.dtype == torch.bfloat16  # fp16 would turn values above 65,504 into infinity


def test_calibration_never_overlaps_with_evaluation(all_puzzles):
    evaluation = all_puzzles[:300]
    calib, val = split_calibration_puzzles(all_puzzles, evaluation, 50, 20)
    ids = [{p.id for p in group} for group in (evaluation, calib, val)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    with pytest.raises(ValueError, match="unused puzzles"):
        split_calibration_puzzles(all_puzzles, all_puzzles, 5, 5)


def test_training_beats_the_bias_only_control_and_is_reused_safely(
    rotated, all_puzzles, yes_no, tmp_path, capsys
):
    info, readout = rotated
    run = RunFolder("tuned", "test", tmp_path)
    evaluation = all_puzzles[:20]

    def get(rank, puzzles):
        settings = TunedLensSettings(rank=rank, **FAST)
        return get_tuned_lens(info, readout, all_puzzles, puzzles, settings, run, show_progress=False)

    bias_only, bias_fit = get(0, evaluation)
    tuned, tuned_fit = get(8, evaluation)
    early = slice(0, 5)
    assert (tuned_fit["val_kl"] <= tuned_fit["val_kl_plain"] + 1e-6).all()
    assert bias_fit["val_kl"][early].mean() < bias_fit["val_kl_plain"][early].mean()
    assert tuned_fit["val_kl"][early].mean() < 0.8 * bias_fit["val_kl"][early].mean()

    # Same settings: the saved lens is reused and reads exactly the same.
    capsys.readouterr()
    again, again_fit = get(8, evaluation)
    assert "Reusing" in capsys.readouterr().out
    states = torch.randn(3, info.d_model)
    torch.testing.assert_close(again.transport(states, 2), tuned.transport(states, 2))
    np.testing.assert_allclose(again_fit["val_kl"], tuned_fit["val_kl"])

    # A new evaluation sample that contains a training puzzle must force a new lens.
    _, saved = TunedLens.load(run.find("tuned_lens_rank_8.pt"))
    leaked = [p for p in all_puzzles if p.id in set(saved["calib_ids"])]
    get(8, evaluation + leaked[:1])
    assert "training a new lens" in capsys.readouterr().out
    _, fresh = TunedLens.load(run.find("tuned_lens_rank_8.pt"))
    assert leaked[0].id not in fresh["calib_ids"] + fresh["val_ids"]


def test_runs_have_their_own_folders_and_a_copy_on_drive(tmp_path):
    import pandas as pd

    for mode in ("pilot", "full"):
        run = RunFolder("exp", mode, tmp_path / "local", tmp_path / "drive")
        run.table(pd.DataFrame({"mode": [mode]}), "summary")
        run.json({"n": np.int64(3), "a": np.arange(2)}, "info")
    for place in ("local", "drive"):
        for mode in ("pilot", "full"):
            assert mode in (tmp_path / place / "exp" / mode / "summary.csv").read_text()
