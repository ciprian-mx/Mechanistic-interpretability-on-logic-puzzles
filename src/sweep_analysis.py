"""Experiment 02, step 3: score every step and say what it means.

A *step* goes from depth d to d + 1. It is scored on matched pairs: the prompt of
depth d + 1 against the placebo of depth d (see ``sweep_puzzles``). The two texts have
the same length and the same accusations; only one accused name differs, and with it
the correct answer.

  right way   share of pairs in which the reading moves toward the new correct answer.
              50% is a coin flip, 100% is perfect.

The right direction alternates: 0 -> 1 should push toward "no", 1 -> 2 toward "yes", and
so on. That is what makes the test strict. A habit such as "more accusations, more no" is
right at every second step and wrong at the others; only following the chain is right at
several steps in a row.

All tests treat one family as one observation, because its prompts are not independent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .stats_utils import bootstrap_ci, first_lasting, sign_flip_test, t_values
from .sweep_puzzles import MAX_DEPTH
from .sweep_run import SweepReadings

STEPS = [f"{depth} → {depth + 1}" for depth in range(MAX_DEPTH)]
RIGHT_DIRECTION = np.array([-1 if depth % 2 == 0 else 1 for depth in range(MAX_DEPTH)])
MIN_RUN = 3  # a step "appears" where it starts to be significant for three layers in a row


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
    the share of redraws in which the step appears at all.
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
            }
        )
    return pd.DataFrame(rows)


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
    One row per word pair, hop and layer; ``p`` is corrected for all of them. Hop 1 can also
    reflect that the name was mentioned before, so hops 2 and up are the real evidence.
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


def yes_rates(table: pd.DataFrame, by: str) -> pd.DataFrame:
    """Share of "yes" (in %) per depth and per value of ``by``, chain prompts only."""
    chains = table[table["edit"] == "chain"]
    return 100 * chains.pivot_table(index=by, columns="depth", values="says_yes", sort=False)


def classify(steps: pd.DataFrame) -> str:
    """Name the behaviour behind the quick answers: "habit", "counting", "one hop" or "multi-step"."""
    n_steps = reach(steps)
    if n_steps == 0:
        return "habit"
    if n_steps > 1:
        return "multi-step"
    # Steps 1 → 2, 3 → 4 and 5 → 6 should push toward "yes". A model that merely counts
    # accusations pushes them toward "no" as well.
    return "counting" if steps["wrong_way"].iloc[1::2].any() else "one hop"


_MEANING = {
    "habit": (
        "HABIT: an accusation against the main witness moves the quick answer no more than an "
        "irrelevant accusation does.",
        "The depth × layer question cannot be asked about an answer that ignores the logic. Look at "
        "the free replies, then fine-tune on answers only and repeat this sweep.",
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
        "MULTI-STEP: the quick answer follows the chain for {n_steps} steps in a row. No counting "
        "habit can do that.",
        "Patch each step at its own first layer to test that one hop causes the next.",
    ),
}


def verdict(
    table: pd.DataFrame,
    steps: pd.DataFrame,
    layers: pd.DataFrame,
    free: pd.DataFrame | None = None,
) -> str:
    """Say in plain words what the sweep shows and what to do next.

    ``steps`` comes from ``answer_steps`` and ``layers`` from ``first_layers`` (all lenses).
    """
    chains = table[table["edit"] == "chain"]
    share_yes = (chains["correct_answer"] == "yes").mean()
    n_steps = reach(steps)
    meaning, advice = _MEANING[classify(steps)]
    lines = [
        f'The quick answer is "yes" in {100 * chains["says_yes"].mean():.0f}% of the chains and '
        f"right in {100 * chains['correct'].mean():.0f}%. Always saying the same word would be "
        f"right in {100 * max(share_yes, 1 - share_yes):.0f}%.",
        meaning.format(n_steps=n_steps),
    ]
    later = [step for step, follows in zip(steps["step"], steps["follows"]) if follows][n_steps:]
    if later:
        lines.append(f"Later steps that also move the right way: {', '.join(later)}.")
    wrong = list(steps.loc[steps["wrong_way"], "step"])
    if wrong:
        lines.append(f"Steps that move the WRONG way: {', '.join(wrong)}.")

    seen = layers.dropna(subset=["first_layer"])
    for lens, found in seen.groupby("lens", sort=False):
        places = ", ".join(f"{row.step} at L{row.first_layer:.0f}" for row in found.itertuples())
        lines.append(f"{lens} lens, first lasting layer: {places}.")
    if seen.empty:
        lines.append("No lens shows any step for three layers in a row.")
    hidden = [s for s in STEPS if s in set(seen["step"]) - set(steps.loc[steps["follows"], "step"])]
    if hidden:
        lines.append(
            f"Seen inside but not in the answer: {', '.join(hidden)}. The model may work this out "
            "and then not use it."
        )
    if free is not None and len(free):
        lines.append(
            f"When it may write first, it is right in {100 * free['correct'].mean():.0f}% of "
            f"{len(free)} chains ({100 * free['finished'].mean():.0f}% of the replies were finished)."
        )
    lines.append(f"NEXT: {advice}")
    return "\n".join(f"- {line}" for line in lines)
