"""Experiment 02, step 3: score every step and say what it means.

A *step* goes from depth d to d + 1. It is scored on matched pairs: the prompt of
depth d + 1 against the placebo of depth d (see ``sweep_puzzles``). The two texts have
the same length and the same accusations; only one accused name differs, and with it
the correct answer.

  right way   share of pairs in which the reading moves toward the new correct answer.
              50% is a coin flip, 100% is perfect.

The right direction alternates: 0 -> 1 should push toward "no", 1 -> 2 toward "yes", and
so on. That is what makes the test strict. A habit pushes every step the same way, so it is
right at every second step and wrong at the others. Only following the chain gets three
steps in a row right.

All tests treat one family as one observation, because its prompts are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats_utils import bootstrap_ci, first_lasting, sign_flip_test, slope_test, t_values
from .sweep_puzzles import MAX_DEPTH
from .sweep_run import SweepReadings

STEPS = [f"{depth} → {depth + 1}" for depth in range(MAX_DEPTH)]
RIGHT_DIRECTION = np.array([-1 if depth % 2 == 0 else 1 for depth in range(MAX_DEPTH)])
MIN_RUN = 3  # a step "appears" where it starts to be significant for three layers in a row
MIN_STORIES = 5  # fewer stories are too few for a slope
TRACKED_HOPS = (2, 3, 4)  # hops that must be right at the same layer (see ``tracked_layers``)
READABLE = 0.7  # a lens can read the story where its reading correlates this much with the answer


def _rows(table: pd.DataFrame, edit: str) -> np.ndarray:
    """Row numbers of the prompts, arranged as ``[family, condition, depth]``.

    A condition is one combination of sentence order and answer format.
    """
    chosen = table[table["edit"] == edit]
    grid = (
        chosen.assign(row=chosen.index)
        .pivot(index="family", columns=["order", "answer_format", "depth"], values="row")
        .sort_index(axis=1)
    )
    if grid.isna().any().any():
        raise ValueError("The design is incomplete: some prompts of the sweep are missing.")
    return grid.to_numpy(dtype=int).reshape(len(grid), -1, chosen["depth"].nunique())


def step_effects(values: np.ndarray, table: pd.DataFrame, order: str | None = None) -> np.ndarray:
    """How far each reading moves in the right direction: ``[family, condition, step, ...]``.

    ``values`` holds one reading (or an array of readings) per row of ``table``.
    Positive means toward the new correct answer.
    """
    if order is not None:
        table = table[table["order"] == order]
    deeper = values[_rows(table, "chain")[:, :, 1:]]
    placebo = values[_rows(table, "placebo")]
    direction = RIGHT_DIRECTION.reshape(1, 1, -1, *[1] * (values.ndim - 1))
    return direction * (deeper - placebo)


def right_way(effects: np.ndarray) -> np.ndarray:
    """Percentage of matched pairs that move the right way (no movement counts half)."""
    return 100 * ((effects > 0) + 0.5 * (effects == 0)).mean(axis=(0, 1))


def answer_steps(table: pd.DataFrame, order: str | None = None) -> pd.DataFrame:
    """Does the model's quick answer follow each step? One row per step.

    ``change`` is the average movement of the gap in the right direction (in logits)
    and ``follows`` says whether that movement is significant.
    """
    effects = step_effects(table["gap"].to_numpy(), table, order)
    test = sign_flip_test(effects.mean(axis=1))
    per_family = 100 * ((effects > 0) + 0.5 * (effects == 0)).mean(axis=1)
    intervals = [bootstrap_ci(per_family[:, step]) for step in range(MAX_DEPTH)]
    return pd.DataFrame(
        {
            "step": STEPS,
            "correct_change": ["yes → no" if d < 0 else "no → yes" for d in RIGHT_DIRECTION],
            "right_way": [interval[0] for interval in intervals],
            "low": [interval[1] for interval in intervals],
            "high": [interval[2] for interval in intervals],
            "change": effects.mean(axis=(0, 1)),
            "p": test.p,
            "follows": test.positive,
            "wrong_way": test.negative,
        }
    )


def reach(steps: pd.DataFrame) -> int:
    """How many steps in a row, starting from 0 → 1, does the answer follow?"""
    count = 0
    for follows in steps["follows"]:
        if not follows:
            break
        count += 1
    return count


def proven_steps(steps: pd.DataFrame) -> int:
    """How many steps in a row are beyond doubt?

    Two in a row do not prove two hops: one real hop plus a small push toward "yes" at every
    later step looks exactly the same, and the pilot showed such a push. From three on, the
    answer has turned around twice, which no one-way push can do.
    """
    return _beyond_doubt(reach(steps))


def _beyond_doubt(steps_in_a_row: int) -> int:
    return 1 if steps_in_a_row == 2 else steps_in_a_row


def one_way_push(table: pd.DataFrame, first_step: int = 1) -> dict[str, float] | None:
    """Do all steps from ``first_step`` on push the answer the same way, right or wrong?

    ``push`` is the average movement toward "yes" in logits (negative: toward "no"). Steps
    that should say "yes" and steps that should say "no" count equally, so a model that
    follows the logic adds nothing to it. None if too few steps are left.
    """
    toward = RIGHT_DIRECTION[first_step:]
    if len(set(toward)) < 2:
        return None
    raw = toward * step_effects(table["gap"].to_numpy(), table).mean(axis=1)[:, first_step:]
    per_family = (raw[:, toward > 0].mean(axis=1) + raw[:, toward < 0].mean(axis=1)) / 2
    push, low, high = bootstrap_ci(per_family)
    return {"push": push, "low": low, "high": high, "p": float(sign_flip_test(per_family[:, None]).p[0])}


def _levels(table: pd.DataFrame, edit: str, values: np.ndarray | None = None) -> np.ndarray:
    """The gap of every family at every depth, averaged over all prompts in ``table``.

    ``values`` can replace the gap of the answer, for example by the readings at every layer.
    It needs one row for every row number (index) of ``table``.
    """
    rows = table[table["edit"] == edit]
    chosen = rows["gap"].to_numpy() if values is None else values[rows.index]
    flat = pd.DataFrame(chosen.reshape(len(rows), -1).astype(float))
    means = flat.groupby([rows["family"].to_numpy(), rows["depth"].to_numpy()]).mean()
    return means.to_numpy().reshape(rows["family"].nunique(), rows["depth"].nunique(), *chosen.shape[1:])


def _own_lean(table: pd.DataFrame) -> np.ndarray:
    """The gap of every family before anybody accuses the main witness (depth 0)."""
    return _levels(table, "chain")[:, 0]


def _slopes(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Slope of every column of ``y`` over ``x``."""
    x = x - x.mean()
    return x @ (y - y.mean(axis=0)) / max(x @ x, 1e-12)


def _slope_columns(name: str, lean: np.ndarray, values: np.ndarray, n_boot: int, seed: int) -> dict:
    """Slope of every column over the lean, with a 95% interval from redrawing the families."""
    draws = np.random.default_rng(seed).integers(0, len(lean), (n_boot, len(lean)))
    redrawn = np.stack([_slopes(lean[some], values[some]) for some in draws])
    low, high = np.percentile(redrawn, [2.5, 97.5], axis=0)
    return {name: _slopes(lean, values), f"{name}_low": low, f"{name}_high": high}


def story_weight(table: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """How much does the story itself still count after each step? One row per step.

    Some claims sound more believable than others, so every family leans toward "yes" or "no"
    before anybody accuses the main witness. ``placebo`` and ``deeper`` tell how much of that
    lean is left in the answer: 1 is all of it, 0 is nothing (the slope of the gap over the
    gap at depth 0).

    A model that takes an accusation against the main witness seriously should care less
    about his claim, so the weight falls at 0 → 1. If it also sees that the accuser is
    accused, the weight recovers at 1 → 2, falls again at 2 → 3, and so on. ``change`` is
    positive when the weight moves the right way.

    ``answer_steps`` can miss such a reaction. Stories that lean toward "yes" lose some "yes"
    and stories that lean toward "no" lose some "no", so the average hardly moves. The pilot
    looked like that; this test was added after it and before the full run.
    """
    lean = _own_lean(table)
    placebo, deeper = _levels(table, "placebo"), _levels(table, "chain")[:, 1:]  # [family, step]
    change = RIGHT_DIRECTION * (deeper - placebo)
    test = slope_test(lean, change)
    return pd.DataFrame(
        {
            "step": STEPS,
            "should": ["fall" if d < 0 else "recover" for d in RIGHT_DIRECTION],
            **_slope_columns("placebo", lean, placebo, n_boot, seed),
            **_slope_columns("deeper", lean, deeper, n_boot, seed),
            **_slope_columns("change", lean, change, n_boot, seed),
            "p": test.p,
            "follows": (test.p < 0.05) & (test.slope > 0),
            "wrong_way": (test.p < 0.05) & (test.slope < 0),
        }
    )


def remark_control(
    table: pd.DataFrame, accuser: str | None = None, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """Is it the accusation that counts, or only the main witness's name?

    When somebody accuses the main witness, his name also appears a second time. So the same
    speaker also says something harmless about him, compared with the same remark about an
    irrelevant speaker. One row for the accusation (step 0 → 1), one for the remark, and one
    for the difference between the two. Columns:

      push              how far the answer moves toward "no", in logits
      placebo, deeper   the story's weight after the sentence about an irrelevant speaker, and
                        after the one about the main witness (see ``story_weight``)
      lost              how much weight the story loses: ``placebo`` minus ``deeper``

    Every row is tested on its own. The accusation itself counts only if ``difference`` is
    clearly above zero. ``accuser`` keeps only the prompts in which the new sentence comes
    "before" or "after" the main witness's own.
    """
    lean = _own_lean(table)
    if accuser is not None:
        here = table["accuser"] == accuser
        lean = lean[np.isin(np.unique(table["family"]), table.loc[here, "family"])]
        table = table[here]
    placebo = np.stack([_levels(table, edit)[:, 0] for edit in ("placebo", "remark placebo")], axis=1)
    deeper = np.stack([_levels(table, "chain")[:, 1], _levels(table, "remark")[:, 0]], axis=1)
    toward_no = placebo - deeper  # [family, accusation or remark]
    toward_no = np.column_stack([toward_no, toward_no[:, 0] - toward_no[:, 1]])
    pushes = np.array([bootstrap_ci(column, n_boot=n_boot, seed=seed) for column in toward_no.T])
    alone = [toward_no[:, [row]] for row in range(3)]
    index = ["accusation", "harmless remark", "difference"]
    weights = pd.DataFrame(
        {
            **_slope_columns("placebo", lean, placebo, n_boot, seed),
            **_slope_columns("deeper", lean, deeper, n_boot, seed),
        },
        index=index[:2],
    )
    return pd.DataFrame(
        {
            **dict(zip(("push", "push_low", "push_high"), pushes.T)),
            "push_p": [float(sign_flip_test(effect).p[0]) for effect in alone],
            **weights.reindex(index),
            **_slope_columns("lost", lean, toward_no, n_boot, seed),
            "lost_p": [float(slope_test(lean, effect).p[0]) for effect in alone],
        },
        index=pd.Index(index, name="sentence"),
    )


def control_by_position(table: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """``remark_control`` for new sentences that come after or before the main witness's own.

    The two parts are stacked, with the position in the column ``accuser``. ``position_p``
    tests whether the position changes what the accusation does on top of the remark.
    """
    parts = {where: remark_control(table, where, n_boot, seed) for where in ("after", "before")}
    extra = {}
    for where in parts:
        rows = table[table["accuser"] == where]
        accusation = _levels(rows, "placebo")[:, 0] - _levels(rows, "chain")[:, 1]
        extra[where] = accusation - (_levels(rows, "remark placebo") - _levels(rows, "remark"))[:, 0]
    test = slope_test(_own_lean(table), (extra["after"] - extra["before"])[:, None])
    stacked = pd.concat(parts, names=["accuser"]).reset_index()
    return stacked.assign(position_p=float(test.p[0]))


def position_checks(table: pd.DataFrame, n_boot: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Does the result of ``control_by_position`` hold in every part of the data?

    One row per part of the prompts and position: how much weight the story loses after an
    accusation and after a harmless remark, and the difference between the two. In "shuffled"
    prompts, chance decides whether the new sentence comes before or after. Parts with fewer
    than ``MIN_STORIES`` stories are left out: "main first" prompts have no "before", for example.
    """
    families, lean = np.unique(table["family"]), _own_lean(table)
    strongest = families[np.argsort(-np.abs(lean - np.median(lean)))[: len(families) // 5]]
    parts = {"all prompts": table}
    for column in ("order", "answer_format"):
        parts |= {f"only {name}": rows for name, rows in table.groupby(column, sort=False)}
    parts["without the fifth of the stories that lean most"] = table[~table["family"].isin(strongest)]
    rows = []
    for name, part in parts.items():
        for where in ("after", "before"):
            stories = part.loc[part["accuser"] == where, "family"].nunique()
            if stories < MIN_STORIES:
                continue
            control = remark_control(part, where, n_boot, seed)
            low, high, p = control.loc["difference", ["lost_low", "lost_high", "lost_p"]]
            rows.append(
                {"prompts": name, "accuser": where, "stories": stories, **control["lost"]}
                | {"low": low, "high": high, "p": p}
            )
    sentences = ["accusation", "harmless remark", "difference"]
    return pd.DataFrame(rows, columns=["prompts", "accuser", "stories", *sentences, "low", "high", "p"])


def accusation_counts(control: pd.DataFrame, measure: str) -> bool:
    """Does an accusation do clearly more than a harmless remark? ``measure``: "push" or "lost"."""
    difference = control.loc["difference"]
    return bool(difference[f"{measure}_p"] < 0.05 and difference[measure] > 0)


def story_weight_by_layer(readings: SweepReadings, lens: str) -> pd.DataFrame:
    """``change`` of ``story_weight`` at every layer, read by one lens at the answer position.

    ``p`` is corrected for all steps and layers of this lens.
    """
    values = readings.tail_gap[:, readings.lens_index(lens), :, -1]
    effects = step_effects(values, readings.table).mean(axis=1)  # [family, step, layer]
    test = slope_test(_own_lean(readings.table), effects)
    return _long_table(
        {"change": test.slope, "p": test.p, "significant": test.p < 0.05},
        rows=("step", STEPS),
        columns=("layer", range(readings.n_layers)),
    ).assign(lens=lens)


def accusation_by_layer(
    readings: SweepReadings, lens: str, accuser: str | None = None, n_boot: int = 2000, seed: int = 0
) -> pd.DataFrame:
    """``remark_control`` at every layer: from which layer on does the accusation itself count?

    Readings grow from layer to layer. To make layers comparable, every effect is a share of
    the story's own lean, as the same lens reads it at the same layer. One row per layer:

      accusation, remark   share of the lean that is lost
      difference           what the accusation takes away on top of the harmless remark, with a
                           95% interval from redrawing the families
      p, counts            p of the difference, corrected for all layers of this lens, and
                           whether the accusation takes away clearly more

    The shares are empty where the lens cannot read the story yet (see ``READABLE``). For
    ``accuser`` see ``remark_control``.
    """
    table = readings.table
    values = readings.tail_gap[:, readings.lens_index(lens), :, -1]  # [prompt, layer]
    lean = _own_lean(table)
    story = _levels(table, "chain", values)[:, 0]  # [family, layer]
    table = table if accuser is None else table[table["accuser"] == accuser]
    accusation = _levels(table, "placebo", values)[:, 0] - _levels(table, "chain", values)[:, 1]
    remark = (_levels(table, "remark placebo", values) - _levels(table, "remark", values))[:, 0]
    readable = _slopes(lean, story) * lean.std() >= READABLE * story.std(axis=0).clip(1e-12)

    def share_lost(effect: np.ndarray, some: np.ndarray | slice = slice(None)) -> np.ndarray:
        whole = _slopes(lean[some], story[some])
        empty = np.full(len(whole), np.nan)
        return np.divide(_slopes(lean[some], effect[some]), whole, out=empty, where=readable)

    draws = np.random.default_rng(seed).integers(0, len(lean), (n_boot, len(lean)))
    redrawn = [share_lost(accusation - remark, some) for some in draws]
    low, high = np.percentile(redrawn, [2.5, 97.5], axis=0)
    test = slope_test(lean, accusation - remark)
    return pd.DataFrame(
        {
            "lens": lens,
            "layer": range(readings.n_layers),
            "accusation": share_lost(accusation),
            "remark": share_lost(remark),
            "difference": share_lost(accusation - remark),
            "difference_low": low,
            "difference_high": high,
            "p": test.p,
            "counts": readable & (test.p < 0.05) & (test.slope > 0),
        }
    )


def layer_steps(
    readings: SweepReadings, lens: str, tail_token: int = -1, order: str | None = None
) -> pd.DataFrame:
    """Score every step at every layer for one lens: one row per step and layer.

    ``p`` is corrected for all steps and layers of this lens. ``significant`` cells can
    point either way: ``right_way`` above or below 50% tells which.
    """
    values = readings.tail_gap[:, readings.lens_index(lens), :, tail_token]
    effects = step_effects(values, readings.table, order)  # [family, condition, step, layer]
    test = sign_flip_test(effects.mean(axis=1))
    return _long_table(
        {"right_way": right_way(effects), "t": test.t, "p": test.p, "significant": test.p < 0.05},
        rows=("step", STEPS),
        columns=("layer", range(readings.n_layers)),
    ).assign(lens=lens)


def _long_table(blocks: dict[str, np.ndarray], rows: tuple, columns: tuple) -> pd.DataFrame:
    """Turn ``[row, column]`` arrays into a table with one line per cell."""
    index = pd.MultiIndex.from_product([rows[1], columns[1]], names=[rows[0], columns[0]])
    return pd.DataFrame({name: block.ravel() for name, block in blocks.items()}, index=index).reset_index()


def first_layers(readings: SweepReadings, lens: str, n_boot: int = 300, seed: int = 0) -> pd.DataFrame:
    """The layer at which each step first appears and then lasts (see ``MIN_RUN``).

    ``low`` and ``high`` give a 95% interval from redrawing the families; ``found`` is
    the share of redraws in which the step appears at all. ``together`` is the first layer
    from which this step AND all steps before it are right at once. Steps that are right only
    at different layers prove nothing, because a one-way push can change its direction from
    one layer to the next.
    """
    values = readings.tail_gap[:, readings.lens_index(lens), :, -1]
    effects = step_effects(values, readings.table).mean(axis=1)  # [family, step, layer]
    test = sign_flip_test(effects)
    rng = np.random.default_rng(seed)
    redraws = []
    for _ in range(n_boot):
        t = t_values(effects[rng.integers(0, len(effects), len(effects))])
        redraws.append([first_lasting(row > test.critical_t, MIN_RUN) for row in t])
    redrawn = np.array(redraws, dtype=float)  # None becomes NaN
    rows = []
    for step, name in enumerate(STEPS):
        layers = redrawn[~np.isnan(redrawn[:, step]), step]
        first = first_lasting(test.positive[step], MIN_RUN)
        low, high = np.percentile(layers, [2.5, 97.5]) if first is not None else (np.nan, np.nan)
        rows.append(
            {
                "lens": lens,
                "step": name,
                "first_layer": np.nan if first is None else first,
                "low": low,
                "high": high,
                "found": len(layers) / n_boot,
                "together": first_lasting(test.positive[: step + 1].all(axis=0), MIN_RUN),
            }
        )
    return pd.DataFrame(rows).astype({"together": float})


def tail_map(readings: SweepReadings, lens: str, step: int) -> pd.DataFrame:
    """Score one step at every layer and every token from the question mark to the answer."""
    values = readings.tail_gap[:, readings.lens_index(lens)]  # [prompt, layer, token]
    effects = step_effects(values, readings.table)[:, :, step]  # [family, condition, layer, token]
    test = sign_flip_test(effects.mean(axis=1))
    return _long_table(
        {"right_way": right_way(effects), "p": test.p, "significant": test.p < 0.05},
        rows=("layer", range(readings.n_layers)),
        columns=("token", range(len(readings.tail_tokens))),
    ).assign(lens=lens, step=STEPS[step])


def witness_steps(readings: SweepReadings, lens: str) -> pd.DataFrame:
    """Follow one new accusation through the chain, witness by witness.

    Only "main last" prompts are used: there everyone speaks after their own accuser, so
    a status CAN be known when the sentence ends. A new accusation flips the accused
    witness (hop 1: believed → not believed), then the one they accuse (hop 2: not believed
    → believed), and so on down to the main witness.

    If the model works out one status per few layers, later hops appear at deeper layers.
    One row per word pair, hop and layer; ``p`` is corrected for all of them. Single rows
    prove little (see ``tracked_layers``).
    """
    table = readings.table[readings.table["order"] == "main last"]
    values = readings.sentence_gap[:, readings.lens_index(lens)]  # [prompt, layer, sentence, pair]
    deeper = values[_rows(table, "chain")[:, :, 1:]]  # [family, format, step, layer, sentence, pair]
    placebo = values[_rows(table, "placebo")]
    change = (deeper - placebo).mean(axis=1)  # the answer format comes later in the text
    last_sentence = values.shape[2] - 1

    hops = []
    for hop in range(1, MAX_DEPTH + 1):
        # The step d → d + 1 starts at witness d, who is hop 1; witness d + 1 - hop is hop ``hop``.
        # In "main last" order, witness k says sentence ``last_sentence - k``.
        flips = [change[:, step, :, last_sentence - (step + 1 - hop)] for step in range(hop - 1, MAX_DEPTH)]
        toward_new_status = -1 if hop % 2 == 1 else 1
        hops.append(toward_new_status * np.stack(flips, axis=1))  # [family, step, layer, pair]
    effects = np.stack([hop.mean(axis=1) for hop in hops], axis=1)  # [family, hop, layer, pair]
    shares = np.stack([right_way(hop) for hop in hops])  # [hop, layer, pair]
    test = sign_flip_test(effects)
    tables = [
        _long_table(
            {
                "right_way": shares[..., pair],
                "p": test.p[..., pair],
                "significant": test.p[..., pair] < 0.05,
            },
            rows=("hop", range(1, MAX_DEPTH + 1)),
            columns=("layer", range(readings.n_layers)),
        ).assign(words=name, lens=lens)
        for pair, name in enumerate(readings.word_pairs)
    ]
    return pd.concat(tables, ignore_index=True)


def tracked_layers(witnesses: pd.DataFrame) -> pd.DataFrame:
    """Where do hops 2, 3 and 4 ALL move to their new status? One row per lens, words and layer.

    An accusation leaves an echo: whoever speaks afterwards reads a little more like "lying"
    (or like "yes"), whatever is true of them. An echo pushes all hops the same way. Because
    the right direction changes from hop to hop, it looks right at every second hop, in
    stripes. If the echo turns around once along the chain, two neighbouring hops look right
    as well. Three in a row need two turns, so they mean that the statuses are tracked. Hop 1
    does not count, because this witness was named just before.
    """
    right = witnesses["significant"] & (witnesses["right_way"] > 50) & witnesses["hop"].isin(TRACKED_HOPS)
    hits = witnesses[right].groupby(["lens", "words", "layer"], sort=False).size()
    return hits[hits == len(TRACKED_HOPS)].index.to_frame(index=False)


def yes_rates(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Share of "yes" (in %) per depth and per value of ``by``, chain prompts only."""
    chains = table[table["edit"] == "chain"]
    return 100 * chains.pivot_table(index=by, columns="depth", values="says_yes", sort=False)


def classify(steps: pd.DataFrame, story: pd.DataFrame, control: pd.DataFrame) -> str:
    """Name the behaviour behind the quick answers; ``_MEANING`` explains the names.

    ``steps`` comes from ``answer_steps``, ``story`` from ``story_weight`` and ``control``
    from ``remark_control``.
    """
    n_steps = proven_steps(steps)
    if n_steps > 1:
        return "multi-step"  # the direction changed twice, so repeated names cannot explain it
    if n_steps == 1 and accusation_counts(control, "push"):
        # Steps 1 → 2, 3 → 4 and 5 → 6 should push toward "yes". A model that merely counts
        # accusations pushes them toward "no" as well.
        return "counting" if steps["wrong_way"].iloc[1::2].any() else "one hop"
    story_falls = bool(story["follows"].iloc[0])
    if story_falls and accusation_counts(control, "lost"):
        return "discount"
    return "mention" if n_steps == 1 or story_falls else "habit"


_MEANING = {
    "habit": (
        "HABIT: an accusation against the main witness changes the quick answer no more than an "
        "irrelevant accusation does.",
        "The depth × layer question cannot be asked about an answer that ignores the logic. Look at "
        "the free replies, then fine-tune on answers only and repeat this sweep.",
    ),
    "mention": (
        "MENTION: something changes when the main witness is accused, but not clearly more than after a "
        "harmless remark about him. The model may react to his name and not to the accusation.",
        "As long as the accusation itself does not count, there is no step of reasoning to look for. Look "
        "at the free replies, then fine-tune on answers only and repeat this sweep.",
    ),
    "discount": (
        "DISCOUNT: once the main witness is accused, his claim counts less. The model notices the "
        'accusation, but it does not apply the rule, which would be to answer "no".',
        "Patch step 0 → 1 in the stories with the strongest lean (they react most) to find where the "
        "accusation is read. For multi-step reasoning, fine-tune on answers only and repeat this sweep.",
    ),
    "counting": (
        'COUNTING: every accuser added to the chain pushes the quick answer toward "no", even when '
        "he should help the main witness. The model reacts to the chain but does not follow it.",
        "Patch step 0 → 1 to see where accusations are read. For multi-step reasoning, fine-tune on "
        "answers only and repeat this sweep.",
    ),
    "one hop": (
        "ONE HOP: the model notices that somebody accuses the main witness, but not whether that "
        "accuser is accused himself.",
        "Patch the layers where step 0 → 1 appears (depth 1 against the placebo of depth 0) to test "
        "that they really cause the answer.",
    ),
    "multi-step": (
        "MULTI-STEP: the quick answer follows the chain for {n_steps} steps in a row. No habit that "
        "pushes one way can do that.",
        "Patch each step at its own first layer to test that one hop causes the next.",
    ),
}


def verdict(
    table: pd.DataFrame,
    steps: pd.DataFrame,
    story: pd.DataFrame,
    control: pd.DataFrame,
    layers: pd.DataFrame,
    witnesses: pd.DataFrame | None = None,
    free: pd.DataFrame | None = None,
    positions: pd.DataFrame | None = None,
    accusations: pd.DataFrame | None = None,
) -> str:
    """Say in plain words what the sweep shows and what to do next.

    ``steps`` comes from ``answer_steps``, ``story`` from ``story_weight``, ``control`` from
    ``remark_control``, ``positions`` from ``control_by_position``. These come from all lenses:
    ``layers`` from ``first_layers``, ``witnesses`` from ``witness_steps`` and ``accusations``
    from ``accusation_by_layer``, for new sentences after the main witness's own.
    """
    meaning, advice = _MEANING[classify(steps, story, control)]
    lines = [
        _overview(table),
        meaning.format(n_steps=proven_steps(steps)),
        *_about_steps(table, steps),
        _about_story(story),
        *_about_control(steps, story, control),
    ]
    if positions is not None:
        lines.append(_about_positions(positions))
    if accusations is not None:
        lines.append(_about_accusations(accusations))
    lines += _about_layers(steps, layers)
    if witnesses is not None:
        lines.append(_about_witnesses(witnesses))
    if free is not None and len(free):
        lines.append(_about_free_replies(free))
    lines.append(f"NEXT: {advice}")
    return "\n".join(f"- {line}" for line in lines)


def _overview(table: pd.DataFrame) -> str:
    chains = table[table["edit"] == "chain"]
    share_yes = (chains["correct_answer"] == "yes").mean()
    return (
        f'The quick answer is "yes" in {100 * chains["says_yes"].mean():.0f}% of the chains and '
        f"right in {100 * chains['correct'].mean():.0f}%. Always saying the same word would be "
        f"right in {100 * max(share_yes, 1 - share_yes):.0f}%."
    )


def _about_steps(table: pd.DataFrame, steps: pd.DataFrame) -> list[str]:
    lines = []
    if reach(steps) == 2:
        lines.append(
            f"Step {STEPS[1]} moves the right way as well. This does not prove a second hop, because a "
            f'push toward "yes" looks the same. Step {STEPS[2]} would have to be right too.'
        )
    later = [step for step, follows in zip(steps["step"], steps["follows"]) if follows][reach(steps) :]
    if later:
        lines.append(f"Later steps that also move the right way: {', '.join(later)}.")
    wrong = list(steps.loc[steps["wrong_way"], "step"])
    if wrong:
        lines.append(f"Steps that move the WRONG way: {', '.join(wrong)}.")
    first = max(1, proven_steps(steps))
    push = one_way_push(table, first)
    if push is not None and push["p"] < 0.05:
        lines.append(
            f'From step {STEPS[first]} on, every accuser pushes the answer toward "'
            f'{"yes" if push["push"] > 0 else "no"}" by {abs(push["push"]):.2f} logits on average, whether '
            "that is right or wrong. This is a habit, not logic."
        )
    return lines


def _about_story(story: pd.DataFrame) -> str:
    first, second = story.iloc[0], story.iloc[1]
    if not first["follows"]:
        return "The story counts as much after an accusation against the main witness as after an irrelevant one."
    recovers = "It recovers" if second["follows"] else "It does not recover"
    return (
        f"When the main witness is accused, only {100 * first['deeper']:.0f}% of the story's own lean is "
        f"left in the answer, against {100 * first['placebo']:.0f}% after an irrelevant accusation. "
        f"{recovers} when his accuser is accused."
    )


def _about_control(steps: pd.DataFrame, story: pd.DataFrame, control: pd.DataFrame) -> list[str]:
    """Only effects that were found need the control."""
    lines = []
    for found, measure, text in (
        (
            reach(steps) > 0,
            "push",
            "Control: compared with the same sentence about somebody else, an accusation against the main "
            "witness moves the answer by {:+.2f} logits and a harmless remark about him by {:+.2f} (minus "
            'means toward "no").',
        ),
        (
            story["follows"].iloc[0],
            "lost",
            "Control: compared with the same sentence about somebody else, an accusation against the main "
            "witness changes the story's weight by {:+.2f} and a harmless remark about him by {:+.2f}.",
        ),
    ):
        if found:
            effect, p = control[measure], control.loc["difference", f"{measure}_p"]
            ending = (
                f" So the accusation itself counts (p = {p:.4f})."
                if accusation_counts(control, measure)
                else f" The difference is not clear (p = {p:.2f}), so this may be a reaction to his name."
            )
            lines.append(text.format(-effect["accusation"], -effect["harmless remark"]) + ending)
    return lines


def _about_positions(positions: pd.DataFrame) -> str:
    lost = positions.pivot(index="accuser", columns="sentence", values="lost")
    p = positions[positions["sentence"] == "difference"].set_index("accuser")["lost_p"]
    parts = [
        f"{where} the main witness has spoken, an accusation takes {lost.loc[where, 'accusation']:.2f} off "
        f"the story's weight and a harmless remark {lost.loc[where, 'harmless remark']:.2f} (p = {p[where]:.4f})"
        for where in ("after", "before")
    ]
    ending = "matters" if positions["position_p"].iloc[0] < 0.05 else "does not clearly matter"
    return f"Position: {parts[0]}; {parts[1]}. So the position {ending} (p = {positions['position_p'].iloc[0]:.4f})."


def _about_accusations(accusations: pd.DataFrame) -> str:
    """``accusations`` holds the prompts in which the new sentence comes after the testimony."""
    found = []
    for lens, rows in accusations.groupby("lens", sort=False):
        first = first_lasting(rows["counts"], MIN_RUN)
        if first is not None:
            found.append(f"{lens} lens from layer {first} on")
    if not found:
        return (
            "Layer by layer, after the testimony: no lens shows an accusation taking away clearly more of "
            f"the story than a harmless remark for {MIN_RUN} layers in a row."
        )
    return (
        "Layer by layer, after the testimony: an accusation takes away clearly more of the story than a "
        f"harmless remark in the {', '.join(found)}."
    )


def _about_layers(steps: pd.DataFrame, layers: pd.DataFrame) -> list[str]:
    seen = layers.dropna(subset=["first_layer"])
    if seen.empty:
        return ["No lens shows any step for three layers in a row."]
    lines, solid, loose = [], set(), set()
    for lens, found in seen.groupby("lens", sort=False):
        places = ", ".join(f"{row.step} at L{row.first_layer:.0f}" for row in found.itertuples())
        lines.append(f"{lens} lens, first lasting layer: {places}.")
        proven = set(STEPS[: _beyond_doubt(int(found["together"].notna().sum()))])
        solid |= proven
        loose |= set(found["step"]) - proven
    if loose - solid:
        lines.append(
            "A step that is right at a layer where its neighbours are wrong fits a one-way push, not logic."
        )
    hidden = [step for step in STEPS if step in solid - set(STEPS[: proven_steps(steps)])]
    if hidden:
        lines.append(
            f"Seen inside but not in the answer: {', '.join(hidden)}. The model may work this out "
            "and then not use it."
        )
    return lines


def _about_witnesses(witnesses: pd.DataFrame) -> str:
    tracked = tracked_layers(witnesses)
    if tracked.empty:
        return (
            "Witness maps: no layer gets hops 2, 3 and 4 right together, so there is no sign that the "
            "statuses are worked out one after the other."
        )
    places = [
        f"{lens} lens, {words}: " + ", ".join(f"L{layer}" for layer in sorted(rows["layer"]))
        for (lens, words), rows in tracked.groupby(["lens", "words"], sort=False)
    ]
    return f"Witness maps: hops 2, 3 and 4 are all right at some layers ({'; '.join(places)})."


def _about_free_replies(free: pd.DataFrame) -> str:
    answered, cut_off = int(free["correct"].notna().sum()), int(free["correct"].isna().sum())
    if not answered:
        return f"All {cut_off} free replies were cut off. Raise free_max_new_tokens."
    text = (
        f"When it may write first, it is right in {100 * free['correct'].mean():.0f}% of {answered} chains."
    )
    if cut_off:
        text += f" {cut_off} replies were cut off and are not counted; raise free_max_new_tokens."
    return text
