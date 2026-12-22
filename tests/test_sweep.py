"""Experiment 02: the design is exact, and the analysis finds what was planted, no more and no less."""

import dataclasses

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch
from fakes import PlantedModel, truth

from src.lenses import JacobianLens, PlainLens, Readout
from src.model_utils import wrap_existing_model
from src.part_data import build_puzzle
from src.sweep_analysis import (
    STEPS,
    answer_steps,
    classify,
    first_layers,
    layer_steps,
    reach,
    tail_map,
    verdict,
    witness_steps,
)
from src.sweep_puzzles import (
    ANSWER_FORMATS,
    MAX_DEPTH,
    N_ACCUSERS,
    ORDERS,
    build_depth_sweep,
    check_sweep,
    show_step,
)
from src.sweep_run import lens_quality, run_free_answers, run_sweep, tokenize_sweep_prompt, words_by_layer
from src.viz_sweep import (
    plot_answers_by_depth,
    plot_lens_quality,
    plot_quick_vs_free,
    plot_steps_by_layer,
    plot_tail_maps,
    plot_witness_maps,
)

# --- The puzzles ----------------------------------------------------------------


def test_design_is_complete(sweep):
    per_family = len(ORDERS) * len(ANSWER_FORMATS) * (2 * MAX_DEPTH + 1)
    assert len(sweep) == 20 * per_family
    assert len({p.puzzle.id for p in sweep}) == len({p.text for p in sweep}) == len(sweep)


def test_a_step_changes_one_name_and_nothing_else(sweep):
    by_place = {(p.family, p.order, p.answer_format, p.depth, p.edit): p for p in sweep}
    for (family, order, answer_format, depth, edit), placebo in by_place.items():
        if edit != "placebo":
            continue
        deeper = by_place[family, order, answer_format, depth + 1, "chain"]
        a, b = placebo.text.split(), deeper.text.split()
        differences = [(x, y) for x, y in zip(a, b, strict=True) if x != y]
        assert len(differences) == 1
        # Both names belong to people who testify, so a repeated name is no clue.
        speakers = {speaker for speaker, _ in deeper.puzzle.statements}
        assert set(differences[0]) <= speakers
        assert placebo.puzzle.binary_label != deeper.puzzle.binary_label


def test_every_prompt_has_the_same_number_of_accusations(sweep):
    assert {len(p.puzzle.attacks) for p in sweep} == {N_ACCUSERS}
    assert {len(p.puzzle.statements) for p in sweep} == {N_ACCUSERS + 1}


def test_orders_are_what_they_say(sweep):
    for prompt in sweep:
        said_by = [prompt.speaker_order.index(k) for k in range(prompt.depth + 1)]  # main witness first
        if prompt.order == "main first":
            assert said_by == sorted(said_by) and prompt.puzzle.is_ordered
        if prompt.order == "main last":
            assert said_by == sorted(said_by, reverse=True)


def test_same_seed_gives_the_same_prompts(all_puzzles):
    source = dict(
        names=sorted({n for p in all_puzzles[:200] for n in p.nodes}),
        claims=[p.claim for p in all_puzzles],
        attack_phrases=[p.attack_phrase for p in all_puzzles],
        n_families=2,
    )
    first, second, other = ([p.text for p in build_depth_sweep(**source, seed=seed)] for seed in (1, 1, 2))
    assert first == second != other


def test_a_broken_design_is_caught(sweep):
    group = [p for p in sweep if (p.family, p.order, p.answer_format) == (0, "main first", "yes or no")]
    check_sweep(group)

    def with_text(prompt, text):
        return dataclasses.replace(prompt, puzzle=build_puzzle(prompt.puzzle.id, text))

    # Swap the names in the last, irrelevant accusation: the logic is the same, but now two sentences differ.
    victim = next(p for p in group if p.depth == 2 and p.edit == "chain")
    speaker, said = victim.puzzle.statements[-1]
    accused = said.split(" is ")[0]
    swapped = victim.text.replace(
        f"Witness {speaker} says that {accused}", f"Witness {accused} says that {speaker}"
    )
    assert swapped != victim.text
    with pytest.raises(AssertionError, match="differ in"):
        check_sweep([with_text(p, swapped) if p is victim else p for p in group])

    deeper = next(p for p in group if p.depth == 3 and p.edit == "chain")
    with pytest.raises(AssertionError, match="solver finds"):
        check_sweep([with_text(p, deeper.text) if p is victim else p for p in group])
    with pytest.raises(AssertionError, match="is missing"):
        check_sweep([p for p in group if p is not victim])
    with pytest.raises(AssertionError, match="same place"):
        check_sweep([*group, victim])


def test_show_step_marks_the_changed_line(sweep):
    text = show_step(sweep, family=1, depth=2)
    assert text.count("->") == 2
    assert "Depth 2: correct answer = yes" in text and "Placebo of depth 2: correct answer = yes" in text
    assert "Depth 3: correct answer = no" in text


# --- Reading the model ------------------------------------------------------------


def test_tokens_are_found_at_sentence_ends_and_tail(sweep, tokenizer):
    for prompt in sweep[::97]:
        tokens = tokenize_sweep_prompt(tokenizer, prompt)
        words = [tokenizer.decode([i]) for i in tokens.ids]
        assert len(tokens.sentence_ends) == N_ACCUSERS + 1
        for end, (speaker, said) in zip(tokens.sentence_ends, prompt.puzzle.statements):
            assert words[end].startswith("\n")
            assert "".join(words[:end]).endswith(f"Witness {speaker} says that {said}")
        tail = "".join(words[i] for i in tokens.tail)
        assert tail.startswith("?\nEnd your answer with:") and tail.endswith("</think>\n\nAnswer:")


def test_batches_and_single_prompts_agree(sweep, tiny_qwen, yes_no):
    readout, some = Readout(tiny_qwen), sweep[:30]
    options = dict(yes_no=yes_no, show_progress=False)
    together = run_sweep(tiny_qwen, readout, some, [PlainLens()], batch_size=16, **options)
    alone = run_sweep(tiny_qwen, readout, some, [PlainLens()], batch_size=1, **options)
    np.testing.assert_allclose(together.tail_gap, alone.tail_gap, atol=1e-5)
    np.testing.assert_allclose(together.sentence_gap, alone.sentence_gap, atol=1e-5)


def test_a_sentence_cannot_know_what_comes_later(sweep, tiny_qwen, yes_no):
    """In "main first" order the main witness speaks before every accusation."""
    prompts = [p for p in sweep if p.family == 0 and p.order == "main first"]
    readings = run_sweep(tiny_qwen, Readout(tiny_qwen), prompts, [PlainLens()], yes_no, show_progress=False)
    first_sentence = readings.sentence_gap[:, 0, :, 0]
    np.testing.assert_allclose(
        first_sentence, np.broadcast_to(first_sentence[:1], first_sentence.shape), atol=1e-5
    )


def test_side_tables(sweep, tiny_qwen, yes_no):
    readout, lenses = Readout(tiny_qwen), [PlainLens()]
    quality = lens_quality(tiny_qwen, readout, sweep[:3], lenses, yes_no)
    assert len(quality) == tiny_qwen.n_layers and abs(quality["kl"].iloc[-1]) < 1e-6
    words = words_by_layer(tiny_qwen, readout, sweep[0], lenses, layers=[0, 7])
    assert list(words.index) == ["L0", "L7"] and words["Plain"].str.count(r"\|").eq(4).all()
    free = run_free_answers(tiny_qwen, sweep[:3], max_new_tokens=3, show_progress=False)
    assert len(free) == 3 and set(free["free_answer"]) <= {"yes", "no", "none"}
    plt.close(plot_lens_quality(quality, tiny_qwen.full_attn_layers))


# --- The analysis, on models with a known mechanism ---------------------------------


def habit(puzzle, layer):
    return -0.4


def counting(puzzle, layer):
    """More accusers in the chain, more "no"."""
    return -0.4 if layer < 5 else 1 - 0.4 * puzzle.depth


def one_hop(puzzle, layer):
    """Sees an accusation against the main witness from layer 5 on, and nothing else."""
    return -0.4 if layer < 5 else (0.4 if puzzle.depth == 0 else -0.8)


def staircase(puzzle, layer):
    """One accuser per layer from layer 5 on, three at most."""
    return truth(min(puzzle.depth, max(layer - 4, 0), 3))


def forgetful(puzzle, layer):
    """Works out step 0 → 1 in the middle layers and then falls back to "no"."""
    return truth(min(puzzle.depth, 1)) if 4 <= layer < 9 else -0.4


def witness_staircase(puzzle, speaker, layer):
    """The status of a witness ``h`` hops away from the last accuser is known from layer 3 + h on."""
    return truth(min(puzzle.node_height[speaker], max(layer - 3, 0)))


def analyse(sweep, tokenizer, yes_no, thought, **options):
    model = PlantedModel(tokenizer, thought, **options)
    info = wrap_existing_model(model, tokenizer, "planted")
    lenses = [PlainLens(), JacobianLens(model.jacobians, "J")]
    readings = run_sweep(info, Readout(info), sweep, lenses, yes_no, batch_size=64, show_progress=False)
    layers = pd.concat(
        [first_layers(readings, name, n_boot=50) for name in readings.lens_names], ignore_index=True
    )
    return readings, answer_steps(readings.table), layers


def found_at(layers, lens="J"):
    rows = layers[(layers["lens"] == lens) & layers["first_layer"].notna()]
    return dict(zip(rows["step"], rows["first_layer"].astype(int)))


@pytest.mark.parametrize(
    "thought, name, steps_in_a_row, first",
    [
        (habit, "habit", 0, {}),
        (counting, "counting", 1, {STEPS[0]: 5, STEPS[2]: 5, STEPS[4]: 5}),
        (one_hop, "one hop", 1, {STEPS[0]: 5}),
        (staircase, "multi-step", 3, {STEPS[0]: 5, STEPS[1]: 6, STEPS[2]: 7}),
        (forgetful, "habit", 0, {STEPS[0]: 4}),
    ],
)
def test_each_mechanism_is_recognised(sweep, tokenizer, yes_no, thought, name, steps_in_a_row, first):
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, thought)
    assert classify(steps) == name
    assert reach(steps) == steps_in_a_row
    assert found_at(layers) == first
    text = verdict(readings.table, steps, layers)
    assert name.upper().replace(" ", "")[:5] in text.upper().replace(" ", "")
    assert ("Seen inside but not in the answer: 0 → 1" in text) == (thought is forgetful)


def test_jacobian_lens_sees_a_staircase_that_the_plain_lens_misses(sweep, tokenizer, yes_no):
    _, _, layers = analyse(sweep, tokenizer, yes_no, staircase, turn_at=8)
    assert found_at(layers, "J") == {STEPS[0]: 5, STEPS[1]: 6, STEPS[2]: 7}
    assert found_at(layers, "Plain") == {STEPS[0]: 8, STEPS[1]: 8, STEPS[2]: 8}


def test_an_accusation_is_followed_from_witness_to_witness(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep, tokenizer, yes_no, habit, witness_thought=witness_staircase)
    table = witness_steps(readings, "J")
    clear = table[(table["words"] == "yes/no") & table["significant"] & (table["right_way"] > 90)]
    assert clear.groupby("hop")["layer"].min().to_dict() == {hop: 3 + hop for hop in range(1, MAX_DEPTH + 1)}

    # Without planted statuses nothing may be found.
    empty, _, _ = analyse(sweep, tokenizer, yes_no, staircase)
    assert not witness_steps(empty, "J")["significant"].any()


def test_tail_map_points_at_the_answer_position(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep, tokenizer, yes_no, one_hop)
    table = tail_map(readings, "J", step=0)
    hits = table[table["significant"]]
    assert set(hits["token"]) == {len(readings.tail_tokens) - 1}
    assert hits["layer"].min() == 5


def test_missing_prompts_stop_the_analysis(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep[:156], tokenizer, yes_no, habit)
    with pytest.raises(ValueError, match="incomplete"):
        answer_steps(readings.table.drop(index=3))


def test_figures_are_drawn(sweep, tokenizer, yes_no, tmp_path):
    readings, steps, _ = analyse(sweep, tokenizer, yes_no, staircase)
    table = readings.table
    free = table[(table["edit"] == "chain") & (table["family"] < 2)].assign(correct=1)
    figures = [
        plot_answers_by_depth(table, steps, "planted"),
        plot_steps_by_layer(pd.concat([layer_steps(readings, lens) for lens in readings.lens_names])),
        plot_tail_maps([tail_map(readings, "J", step) for step in (0, 1)], readings.tail_tokens),
        plot_witness_maps(witness_steps(readings, "J")),
        plot_quick_vs_free(table, free),
    ]
    for i, figure in enumerate(figures):
        figure.savefig(tmp_path / f"{i}.png")
        assert (tmp_path / f"{i}.png").stat().st_size > 10_000
        plt.close(figure)


def test_readings_do_not_depend_on_other_prompts(sweep, tiny_qwen, yes_no):
    """A subset of the sweep gives the same numbers, so pilot and full runs are comparable."""
    readout = Readout(tiny_qwen)
    torch.manual_seed(0)
    some = run_sweep(tiny_qwen, readout, sweep[:26], [PlainLens()], yes_no, show_progress=False)
    more = run_sweep(tiny_qwen, readout, sweep[:60], [PlainLens()], yes_no, show_progress=False)
    np.testing.assert_allclose(some.table["gap"], more.table["gap"][:26], atol=1e-5)
