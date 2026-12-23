"""Experiment 02: the design is exact, and the analysis finds what was planted, no more and no less."""

import dataclasses
import json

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
    accusation_by_layer,
    accusation_counts,
    answer_steps,
    classify,
    control_by_position,
    first_layers,
    layer_steps,
    one_way_push,
    position_checks,
    proven_steps,
    reach,
    remark_control,
    story_weight,
    story_weight_by_layer,
    tail_map,
    tracked_layers,
    verdict,
    witness_steps,
)
from src.sweep_puzzles import (
    ANSWER_FORMATS,
    EDITS,
    MAX_DEPTH,
    N_ACCUSERS,
    ORDERS,
    REMARKS,
    build_depth_sweep,
    check_sweep,
    list_families,
    show_control,
    show_step,
)
from src.sweep_run import (
    lens_quality,
    load_answer_readings,
    run_free_answers,
    run_sweep,
    tokenize_sweep_prompt,
    words_by_layer,
)
from src.viz_sweep import (
    plot_accusation,
    plot_answers_by_depth,
    plot_lens_quality,
    plot_quick_vs_free,
    plot_steps_by_layer,
    plot_story_weight,
    plot_tail_maps,
    plot_witness_maps,
)

PROMPTS_PER_FAMILY = len(ORDERS) * len(ANSWER_FORMATS) * sum(EDITS.values())

# --- The puzzles ----------------------------------------------------------------


def test_design_is_complete(sweep):
    assert PROMPTS_PER_FAMILY == 90 and len(sweep) == 20 * PROMPTS_PER_FAMILY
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


def test_the_remark_control_repeats_the_same_names_without_accusing(sweep):
    by_place = {(p.family, p.order, p.answer_format, p.depth, p.edit): p for p in sweep}

    def new_sentence(design, depth, edit):
        """What changes in the depth 0 prompt: who speaks, about whom, and what they say."""
        before, after = (by_place[*design, *place] for place in ((0, "chain"), (depth, edit)))
        pairs = zip(before.puzzle.statements, after.puzzle.statements, strict=True)
        ((speaker, said),) = [new for old, new in pairs if old != new]
        return speaker, *said.split(" is ", 1)

    for design in {(p.family, p.order, p.answer_format) for p in sweep}:
        accused, placebo = new_sentence(design, 1, "chain"), new_sentence(design, 0, "placebo")
        remark, other = new_sentence(design, 0, "remark"), new_sentence(design, 0, "remark placebo")
        assert accused[:2] == remark[:2] and placebo[:2] == other[:2]  # same speaker, about the same person
        assert remark[2] == other[2] and remark[2] in REMARKS
        puzzle = by_place[*design, 0, "remark"].puzzle
        assert remark[1] == puzzle.main_witness and puzzle.binary_label == "yes"


def test_every_prompt_has_the_same_number_of_accusations(sweep):
    for prompt in sweep:
        assert len(prompt.puzzle.attacks) == N_ACCUSERS - prompt.edit.startswith("remark")
        assert len(prompt.puzzle.statements) == N_ACCUSERS + 1


def test_orders_are_what_they_say(sweep):
    for prompt in sweep:
        said_by = [prompt.speaker_order.index(k) for k in range(prompt.depth + 1)]  # main witness first
        if prompt.order == "main first":
            assert said_by == sorted(said_by) and prompt.puzzle.is_ordered
        if prompt.order == "main last":
            assert said_by == sorted(said_by, reverse=True)


def test_the_accuser_speaks_before_or_after_the_main_witness(sweep):
    for prompt in sweep:
        speakers = [speaker for speaker, _ in prompt.puzzle.statements]
        accuser = speakers[prompt.speaker_order.index(1)]
        comes_after = speakers.index(accuser) > speakers.index(prompt.puzzle.main_witness)
        assert prompt.accuser == ("after" if comes_after else "before")
    found = {order: {p.accuser for p in sweep if p.order == order} for order in ORDERS}
    assert found == {"main first": {"after"}, "main last": {"before"}, "shuffled": {"after", "before"}}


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


def test_show_control_puts_the_four_sentences_side_by_side(sweep):
    lines = show_control(sweep, family=1).splitlines()
    speaker_and_person = [line.split("Witness ")[1].split(" is ")[0] for line in lines]
    assert len(lines) == 4 and "harmless remark" in lines[2] and REMARKS[1] in lines[2]
    assert speaker_and_person[0] == speaker_and_person[2] != speaker_and_person[1] == speaker_and_person[3]


def test_the_list_of_families_tells_each_story(sweep):
    families = list_families(sweep)
    assert list(families["family"]) == list(range(20))
    deepest = {p.family: p for p in sweep if p.depth == 6}
    for row in families.itertuples():
        prompt = deepest[row.family]
        said = dict(prompt.puzzle.statements)
        speakers = row.speakers.split(", ")
        assert said[speakers[0]] == row.claim
        # At depth 6 every speaker accuses the one before them.
        assert all(said[speakers[k]] == f"{speakers[k - 1]} is {row.accusation}" for k in range(1, 7))
    assert list(families["remark"]) == [*REMARKS, *REMARKS]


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
    # A reply that was cut off is neither right nor wrong.
    assert free["correct"].isna().tolist() == (~free["finished"] & (free["free_answer"] == "none")).tolist()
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


def nudged(puzzle, layer):
    """One real hop, and then a small push toward "yes" with every further accuser, as in the pilot."""
    return -0.4 if layer < 5 else (0.6 if puzzle.depth == 0 else -1.5 + 0.3 * puzzle.depth)


def is_named(puzzle):
    """Does anybody else mention the main witness, whatever they say about him?"""
    return any(said.startswith(f"{puzzle.main_witness} is ") for _, said in puzzle.statements)


def name_shy(puzzle, layer):
    """Looks like one hop, but it reacts to the name of the main witness and not to the accusation."""
    return -0.4 if layer < 5 else (-0.8 if is_named(puzzle) else 0.4)


def staircase(puzzle, layer):
    """One accuser per layer from layer 5 on, three at most."""
    return truth(min(puzzle.depth, max(layer - 4, 0), 3))


def forgetful(puzzle, layer):
    """Works out step 0 → 1 in the middle layers and then falls back to "no"."""
    return truth(min(puzzle.depth, 1)) if 4 <= layer < 9 else -0.4


def witness_staircase(puzzle, speaker, layer):
    """The status of a witness ``h`` hops away from the last accuser is known from layer 3 + h on."""
    return truth(min(puzzle.node_height[speaker], max(layer - 3, 0)))


def witness_echo(puzzle, speaker, layer):
    """Every accusation makes all later speakers sound a little less believable, true or not."""
    return -0.5 * puzzle.node_height[speaker] if layer >= 4 else 0.0


def turning_echo(puzzle, speaker, layer):
    """The next two speakers sound more believable, all later ones less."""
    return 0.5 * (2 - abs(puzzle.node_height[speaker] - 2)) if layer >= 4 else 0.0


def turning_push(puzzle, layer):
    """One real hop. Every further accuser pushes toward "no" up to layer 7 and toward "yes" from 8 on."""
    if layer < 4 or puzzle.depth == 0:
        return 0.6 if layer >= 4 else -0.4
    return -0.6 - 0.3 * puzzle.depth if layer < 8 else -1.8 + 0.3 * puzzle.depth


def is_named_early(puzzle):
    """Does somebody mention the main witness before he speaks himself?"""
    for speaker, said in puzzle.statements:
        if speaker == puzzle.main_witness:
            return False
        if said.startswith(f"{puzzle.main_witness} is "):
            return True


def leans(sweep):
    """Each story has its own lean, half of them toward yes and half toward no."""
    claims = sorted({p.puzzle.claim for p in sweep})
    return dict(zip(claims, np.linspace(-1, 1, len(claims))))


def discounting(sweep, doubted=lambda puzzle: puzzle.depth > 0):
    """The lean of a story shrinks once there is doubt in the main witness."""
    lean = leans(sweep)

    def thought(puzzle, layer):
        return lean[puzzle.claim] * (0.3 if layer >= 6 and doubted(puzzle) else 1.0)

    return thought


def name_then_accusation(sweep):
    """The lean shrinks a little at layer 3, where the name is noticed, and more at layer 8 if he is accused."""
    lean = leans(sweep)

    def thought(puzzle, layer):
        accused = puzzle.depth > 0 and layer >= 8
        return lean[puzzle.claim] * (0.2 if accused else 0.7 if is_named(puzzle) and layer >= 3 else 1.0)

    return thought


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
        (nudged, "one hop", 2, {STEPS[0]: 5, STEPS[1]: 5, STEPS[3]: 5, STEPS[5]: 5}),
        (name_shy, "mention", 1, {STEPS[0]: 5}),
        (staircase, "multi-step", 3, {STEPS[0]: 5, STEPS[1]: 6, STEPS[2]: 7}),
        (forgetful, "habit", 0, {STEPS[0]: 4}),
    ],
)
def test_each_mechanism_is_recognised(sweep, tokenizer, yes_no, thought, name, steps_in_a_row, first):
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, thought)
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    assert classify(steps, story, control) == name
    assert reach(steps) == steps_in_a_row
    assert found_at(layers) == first
    text = verdict(readings.table, steps, story, control, layers)
    assert ("So the accusation itself counts" in text) == (steps_in_a_row > 0 and thought is not name_shy)
    assert ("this may be a reaction to his name" in text) == (thought is name_shy)
    assert name.upper().replace(" ", "")[:5] in text.upper().replace(" ", "")
    assert ("Seen inside but not in the answer: 0 → 1" in text) == (thought is forgetful)


def test_a_one_way_push_is_never_called_reasoning(sweep, tokenizer, yes_no):
    """The trap that the pilot revealed: step 1 → 2 is "right" only because every step pushes toward yes."""
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, nudged)
    assert reach(steps) == 2 and proven_steps(steps) == 1
    push = one_way_push(readings.table)
    assert push["p"] < 0.05 and push["low"] > 0
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    text = verdict(readings.table, steps, story, control, layers)
    assert "does not prove a second hop" in text and "fits a one-way push, not logic" in text
    assert 'every accuser pushes the answer toward "yes"' in text

    # Following the logic is not a push, and a habit has none either.
    for thought in (staircase, habit):
        table = analyse(sweep, tokenizer, yes_no, thought)[0].table
        first = max(1, proven_steps(answer_steps(table)))
        assert one_way_push(table, first)["p"] > 0.05


@pytest.mark.parametrize("recovers", [False, True])
def test_a_lean_that_shrinks_is_noticed(sweep, tokenizer, yes_no, recovers):
    """The average answer stands still, but the story counts less once the main witness is accused."""
    thought = discounting(sweep, lambda p: truth(p.depth) < 0) if recovers else discounting(sweep)
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, thought)
    story, control = story_weight(readings.table, n_boot=200), remark_control(readings.table, n_boot=200)
    assert reach(steps) == 0 and classify(steps, story, control) == "discount"
    first = story.iloc[0]
    assert first["placebo"] == pytest.approx(1, abs=0.15) and first["deeper"] == pytest.approx(0.3, abs=0.15)
    assert story["follows"].tolist() == ([True] * 6 if recovers else [True] + [False] * 5)
    text = verdict(readings.table, steps, story, control, layers)
    assert ("It recovers" if recovers else "It does not recover") in text

    by_layer = story_weight_by_layer(readings, "J")
    clear = by_layer[by_layer["significant"] & (by_layer["change"] > 0)]
    assert clear.groupby("step")["layer"].min()[STEPS[0]] == 6
    assert set(clear["step"]) == (set(STEPS) if recovers else {STEPS[0]})
    plt.close(plot_story_weight(story))


def test_the_remark_control_tells_an_accusation_from_a_name(sweep, tokenizer, yes_no):
    """Both models trust the story less at step 0 → 1, but only one of them because of the accusation."""
    found = {}
    for name, doubted in (("accusation", lambda puzzle: puzzle.depth > 0), ("name", is_named)):
        readings, steps, layers = analyse(sweep, tokenizer, yes_no, discounting(sweep, doubted))
        story, control = story_weight(readings.table, n_boot=200), remark_control(readings.table, n_boot=200)
        assert story["follows"].iloc[0]
        first = story.iloc[0]
        for column in ("placebo", "deeper", "placebo_low", "deeper_high"):  # the same numbers in both tables
            assert control.loc["accusation", column] == pytest.approx(first[column])
        assert control.loc["accusation", "lost"] == pytest.approx(first["change"])
        found[name] = (
            classify(steps, story, control),
            control["lost"],
            verdict(readings.table, steps, story, control, layers),
        )
    assert found["accusation"][0] == "discount" and found["name"][0] == "mention"
    assert found["accusation"][1]["harmless remark"] == pytest.approx(0, abs=0.15)
    assert found["name"][1]["harmless remark"] == pytest.approx(0.7, abs=0.15)
    assert "So the accusation itself counts" in found["accusation"][2]
    assert "this may be a reaction to his name" in found["name"][2]


def test_the_layer_at_which_the_accusation_itself_counts(sweep, tokenizer, yes_no):
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, name_then_accusation(sweep))
    rows = accusation_by_layer(readings, "J", n_boot=200)
    assert not rows["counts"].iloc[:8].any() and rows["counts"].iloc[8:].all()
    np.testing.assert_allclose(rows["remark"].iloc[4:], 0.3, atol=0.15)
    np.testing.assert_allclose(rows["accusation"].iloc[4:8], 0.3, atol=0.15)
    np.testing.assert_allclose(rows["accusation"].iloc[8:], 0.8, atol=0.15)
    assert (rows["difference_low"] <= rows["difference"]).all()
    assert (rows["difference"] <= rows["difference_high"]).all()

    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    last = rows.iloc[-1]  # at the last layer every lens reads the answer itself
    assert last["difference"] == pytest.approx(control.loc["difference", "lost"], abs=1e-3)
    text = verdict(readings.table, steps, story, control, layers, accusations=rows)
    assert "in the J lens from layer 8 on" in text

    readings, steps, layers = analyse(sweep, tokenizer, yes_no, discounting(sweep, is_named))
    rows = accusation_by_layer(readings, "J", n_boot=50)
    assert not rows["counts"].any()
    assert "no lens shows an accusation taking away" in verdict(
        readings.table, steps, story, control, layers, accusations=rows
    )


def test_the_position_of_the_new_sentence_can_matter(sweep, tokenizer, yes_no):
    """Before the testimony everything counts, after it only an accusation: the average hides this."""
    thought = discounting(sweep, lambda puzzle: puzzle.depth > 0 or is_named_early(puzzle))
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, thought)
    positions = control_by_position(readings.table, n_boot=100)
    lost = positions.pivot(index="accuser", columns="sentence", values="lost")
    noise = 0.25  # each position holds only half of the prompts
    np.testing.assert_allclose(lost["accusation"], 0.7, atol=noise)
    assert lost.loc["after", "harmless remark"] == pytest.approx(0, abs=noise)
    assert lost.loc["before", "harmless remark"] == pytest.approx(0.7, abs=noise)
    assert positions["position_p"].iloc[0] < 0.01

    after, before = (accusation_by_layer(readings, "J", where, n_boot=50) for where in ("after", "before"))
    assert (
        after["counts"].iloc[6:].all() and not after["counts"].iloc[:6].any() and not before["counts"].any()
    )
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    text = verdict(readings.table, steps, story, control, layers, positions=positions, accusations=after)
    assert "So the position matters" in text and "in the J lens from layer 6 on" in text

    checks = position_checks(readings.table, n_boot=20).set_index(["prompts", "accuser"])
    families = readings.table["family"].nunique()
    assert checks.loc["only shuffled", "stories"].sum() == families
    assert (
        checks.loc["without the fifth of the stories that lean most", "stories"].eq(families * 4 // 5).all()
    )
    assert list(checks.loc["only main first"].index) == ["after"]
    assert list(checks.loc["only main last"].index) == ["before"]
    everywhere = checks.loc["all prompts"]
    assert everywhere.loc["after", "difference"] == pytest.approx(
        lost.loc["after", "accusation"] - lost.loc["after", "harmless remark"]
    )
    assert (
        checks.loc[("only main first", "after"), "p"] < 0.05 < checks.loc[("only main last", "before"), "p"]
    )

    # A slope through a handful of stories means nothing, so such parts are left out.
    def first(n):
        return readings.table[readings.table["family"] < n].reset_index(drop=True)

    few, fewer = position_checks(first(6), n_boot=20), position_checks(first(4), n_boot=20)
    assert few["stories"].min() >= 5 and {"all prompts", "only main first"} <= set(few["prompts"])
    assert fewer.empty and list(fewer.columns) == list(few.columns)

    readings, _, _ = analyse(sweep, tokenizer, yes_no, discounting(sweep))
    assert control_by_position(readings.table, n_boot=20)["position_p"].iloc[0] > 0.05


def test_a_lens_that_cannot_read_the_story_gives_no_shares(sweep, tokenizer, yes_no):
    """Dividing by a lean of about zero would give huge shares that mean nothing."""
    lean = leans(sweep)
    late = analyse(sweep, tokenizer, yes_no, lambda puzzle, layer: lean[puzzle.claim] * (layer >= 5))[0]
    rows = accusation_by_layer(late, "J", n_boot=20)
    assert rows["accusation"].iloc[:5].isna().all() and rows["accusation"].iloc[5:].notna().all()


def test_a_finished_run_can_be_opened_again(sweep, tokenizer, yes_no, tmp_path):
    readings = analyse(sweep, tokenizer, yes_no, discounting(sweep))[0]
    readings.lens_names = ["Plain", "J"]
    readings.table.to_csv(tmp_path / "answers.csv", index=False)
    np.savez_compressed(tmp_path / "readings_answer.npz", gap=readings.tail_gap[..., -1])
    info = {"lens_info": {"J": {}}, "tail_tokens": readings.tail_tokens}
    (tmp_path / "run_info.json").write_text(json.dumps(info), encoding="utf-8")
    again = load_answer_readings(tmp_path)
    for lens in ("Plain", "J"):
        pd.testing.assert_frame_equal(
            accusation_by_layer(again, lens, n_boot=20), accusation_by_layer(readings, lens, n_boot=20)
        )
    assert again.tail_tokens == readings.tail_tokens[-1:]


def test_story_weight_finds_nothing_in_a_habit(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep, tokenizer, yes_no, habit)
    assert not story_weight(readings.table, n_boot=50)["follows"].any()
    control = remark_control(readings.table, n_boot=50)
    assert not accusation_counts(control, "push") and not accusation_counts(control, "lost")


def test_jacobian_lens_sees_a_staircase_that_the_plain_lens_misses(sweep, tokenizer, yes_no):
    _, _, layers = analyse(sweep, tokenizer, yes_no, staircase, turn_at=8)
    assert found_at(layers, "J") == {STEPS[0]: 5, STEPS[1]: 6, STEPS[2]: 7}
    assert found_at(layers, "Plain") == {STEPS[0]: 8, STEPS[1]: 8, STEPS[2]: 8}


def test_an_accusation_is_followed_from_witness_to_witness(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep, tokenizer, yes_no, habit, witness_thought=witness_staircase)
    table = witness_steps(readings, "J")
    clear = table[(table["words"] == "yes/no") & table["significant"] & (table["right_way"] > 90)]
    assert clear.groupby("hop")["layer"].min().to_dict() == {hop: 3 + hop for hop in range(1, MAX_DEPTH + 1)}
    tracked = tracked_layers(table)
    assert tracked.loc[tracked["words"] == "yes/no", "layer"].min() == 7  # where hop 4 is known

    # Without planted statuses nothing may be found.
    empty, _, _ = analyse(sweep, tokenizer, yes_no, staircase)
    assert not witness_steps(empty, "J")["significant"].any()


def test_an_echo_is_not_tracking(sweep, tokenizer, yes_no):
    """An echo looks right at hops 1, 3 and 5, which must not count as following the chain."""
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, habit, witness_thought=witness_echo)
    table = witness_steps(readings, "J")
    late = table[(table["words"] == "yes/no") & (table["layer"] == 8)].set_index("hop")["right_way"]
    assert (late[[1, 3, 5]] > 80).all() and (late[[2, 4, 6]] < 20).all()
    assert tracked_layers(table).empty
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    text = verdict(readings.table, steps, story, control, layers, table)
    assert "no sign that the statuses are worked out" in text

    # If the echo turns around once, hops 2 and 3 look right together, but hop 4 does not.
    readings, _, _ = analyse(sweep, tokenizer, yes_no, habit, witness_thought=turning_echo)
    table = witness_steps(readings, "J")
    late = table[(table["words"] == "yes/no") & (table["layer"] == 8)].set_index("hop")["right_way"]
    assert (late[[2, 3, 5]] > 80).all() and (late[[1, 4, 6]] < 20).all()
    assert tracked_layers(table).empty


def test_a_push_that_turns_between_layers_is_not_hidden_reasoning(sweep, tokenizer, yes_no):
    """The trap of the full run: every step is right at SOME layer, but never together with the next one."""
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, turning_push)
    rows = layers[layers["lens"] == "J"].set_index("step")
    assert rows["first_layer"].notna().all()
    assert rows["together"].notna().sum() == 2  # 0 → 1 is real, and the push toward "yes" adds 1 → 2
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    text = verdict(readings.table, steps, story, control, layers)
    assert "Seen inside" not in text and "fits a one-way push, not logic" in text

    _, _, layers = analyse(sweep, tokenizer, yes_no, staircase)
    rows = layers[layers["lens"] == "J"].set_index("step")
    assert rows["together"].dropna().to_dict() == {STEPS[0]: 5, STEPS[1]: 6, STEPS[2]: 7}


def test_cut_off_replies_are_reported_not_scored(sweep, tokenizer, yes_no):
    readings, steps, layers = analyse(sweep, tokenizer, yes_no, habit)
    story, control = story_weight(readings.table, n_boot=50), remark_control(readings.table, n_boot=50)
    results = (readings.table, steps, story, control, layers)
    free = pd.DataFrame({"correct": [1, 1, 0, np.nan, np.nan]})
    assert "right in 67% of 3 chains. 2 replies were cut off" in verdict(*results, free=free)
    assert "All 2 free replies were cut off" in verdict(*results, free=free[3:])


def test_tail_map_points_at_the_answer_position(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep, tokenizer, yes_no, one_hop)
    table = tail_map(readings, "J", step=0)
    hits = table[table["significant"]]
    assert set(hits["token"]) == {len(readings.tail_tokens) - 1}
    assert hits["layer"].min() == 5


def test_missing_prompts_stop_the_analysis(sweep, tokenizer, yes_no):
    readings, _, _ = analyse(sweep[: 2 * PROMPTS_PER_FAMILY], tokenizer, yes_no, habit)
    with pytest.raises(ValueError, match="incomplete"):
        answer_steps(readings.table.drop(index=3))


def test_figures_are_drawn(sweep, tokenizer, yes_no, tmp_path):
    readings, steps, _ = analyse(sweep, tokenizer, yes_no, staircase)
    table = readings.table
    free = table[(table["edit"] == "chain") & (table["family"] < 2)].assign(correct=1)
    figures = [
        plot_answers_by_depth(table, steps, "planted"),
        plot_story_weight(
            story_weight(table, n_boot=50),
            remark_control(table, n_boot=50),
            pd.concat([story_weight_by_layer(readings, lens) for lens in readings.lens_names]),
        ),
        plot_accusation(
            control_by_position(table, n_boot=50),
            pd.concat([accusation_by_layer(readings, lens, "after", 20) for lens in readings.lens_names]),
        ),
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
