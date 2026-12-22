"""Experiment 02, step 1: matched witness chains of depth 0 to 6.

A *family* is a cast of eight speakers. Its names, its claim, its accusation phrase
and the place of every sentence stay the same in all its prompts. From one depth to
the next, a single name changes. Example, with the main witness Zoe and her accuser Adam:

    depth 1    Witness Cora says that Nolan is a liar    Nolan never speaks, so this is irrelevant
    depth 2    Witness Cora says that Adam is a liar     now Zoe's accuser is accused himself
    placebo    Witness Cora says that Ivy is a liar      Ivy speaks too, but she is irrelevant

From depth 1 to depth 2 the correct answer flips. In the placebo it does not, although
the same sentence changed in the same way: a stranger's name became a speaker's name.
So comparing "depth 2" with "placebo of depth 1" isolates the logic. Length, wording,
positions and the number of accusations are identical on both sides.

Every prompt is written in the exact wording of the PART dataset, with its names, claims
and accusation phrases, and is checked with the same solver as the dataset.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import cycle, islice
from typing import Any

from .part_data import ParsedPuzzle, build_puzzle, render_part_prompt

MAX_DEPTH = 6
N_ACCUSERS = 7  # one more than MAX_DEPTH, so that even the deepest chain has irrelevant testimony

# Reading order of the sentences.
#   main first: the main witness, then his accuser, then the accuser's accuser, ...
#   main last:  the same list backwards, so everyone speaks AFTER their own accuser
#   shuffled:   one random order per family
ORDERS = ("main first", "main last", "shuffled")

# The last line of the prompt names both answers. Swapping them shows whether the model
# simply prefers the one it read last.
ANSWER_FORMATS = ("yes or no", "no or yes")


@dataclass(frozen=True)
class Family:
    """The parts that all prompts of one family share."""

    number: int
    speakers: tuple[str, ...]  # speakers[0] is the main witness, speakers[k] the k-th accuser
    outsiders: tuple[str, ...]  # outsiders[k] is accused by speaker k while k is not in the chain
    claim: str
    attack_phrase: str
    shuffled: tuple[int, ...]  # reading order of the speakers in the "shuffled" prompts

    def reading_order(self, order: str) -> tuple[int, ...]:
        forwards = tuple(range(len(self.speakers)))
        return {"main first": forwards, "main last": forwards[::-1], "shuffled": self.shuffled}[order]

    def accused_by(self, speaker: int, depth: int, edit: str) -> str:
        """Whom does this speaker accuse?"""
        if speaker <= depth:
            return self.speakers[speaker - 1]  # part of the chain
        if edit == "placebo" and speaker == depth + 1:
            return self.speakers[speaker + 1]  # a speaker, but an irrelevant one
        return self.outsiders[speaker]


@dataclass(frozen=True)
class SweepPrompt:
    """One prompt of the sweep, with its place in the design."""

    family: int
    order: str
    answer_format: str
    depth: int
    edit: str  # "chain", or "placebo" (the control edit; it keeps the depth and the answer)
    speaker_order: tuple[int, ...]  # which speaker says sentence 0, 1, 2, ...
    puzzle: ParsedPuzzle

    @property
    def text(self) -> str:
        return self.puzzle.binary_prompt


def one_token_names(names: Iterable[str], tokenizer: Any) -> list[str]:
    """Keep names that are a single token inside a sentence.

    Then changing a name never changes the length of a prompt, and every sentence
    starts at the same token in all prompts of a family.
    """
    return [n for n in sorted(set(names)) if len(tokenizer.encode(f" {n}", add_special_tokens=False)) == 1]


def _write_prompt(family: Family, order: str, answer_format: str, depth: int, edit: str) -> SweepPrompt:
    speaker_order = family.reading_order(order)
    statements = [
        (
            family.speakers[speaker],
            family.claim
            if speaker == 0
            else f"{family.accused_by(speaker, depth, edit)} is {family.attack_phrase}",
        )
        for speaker in speaker_order
    ]
    prompt_id = f"family {family.number}, {order}, {answer_format}, depth {depth}, {edit}"
    text = render_part_prompt(family.attack_phrase, statements, family.claim, answer_format)
    return SweepPrompt(
        family.number, order, answer_format, depth, edit, speaker_order, build_puzzle(prompt_id, text)
    )


def build_depth_sweep(
    names: Sequence[str],
    claims: Sequence[str],
    attack_phrases: Sequence[str],
    n_families: int,
    orders: Sequence[str] = ORDERS,
    answer_formats: Sequence[str] = ANSWER_FORMATS,
    seed: int = 0,
) -> list[SweepPrompt]:
    """Write all prompts: families x orders x answer formats x (7 depths + 6 placebos)."""
    n_names = 2 * N_ACCUSERS + 1
    if len(set(names)) < n_names:
        raise ValueError(f"Need at least {n_names} different names, got {len(set(names))}.")
    rng = random.Random(seed)

    def balanced(options: Sequence[str]) -> list[str]:
        """Use every option equally often, in random order."""
        options = sorted(set(options))
        rng.shuffle(options)
        return list(islice(cycle(options), n_families))

    family_claims, family_phrases = balanced(claims), balanced(attack_phrases)
    prompts = []
    for number in range(n_families):
        cast = rng.sample(sorted(set(names)), n_names)
        family = Family(
            number=number,
            speakers=tuple(cast[: N_ACCUSERS + 1]),
            outsiders=("", *cast[N_ACCUSERS + 1 :]),  # the main witness accuses nobody
            claim=family_claims[number],
            attack_phrase=family_phrases[number],
            shuffled=tuple(rng.sample(range(N_ACCUSERS + 1), N_ACCUSERS + 1)),
        )
        prompts += [
            _write_prompt(family, order, answer_format, depth, edit)
            for order in orders
            for answer_format in answer_formats
            for edit, depths in (("chain", MAX_DEPTH + 1), ("placebo", MAX_DEPTH))
            for depth in range(depths)
        ]
    check_sweep(prompts)
    return prompts


def check_sweep(prompts: Sequence[SweepPrompt]) -> None:
    """Prove the design on the finished texts; stop at the first violation."""
    by_place = {(p.family, p.order, p.answer_format, p.depth, p.edit): p for p in prompts}
    if len(by_place) != len(prompts):
        raise AssertionError("Two prompts have the same place in the design.")

    for prompt in prompts:  # each prompt alone: does the solver agree with the plan?
        puzzle, expected = prompt.puzzle, "yes" if prompt.depth % 2 == 0 else "no"
        found = (puzzle.shape, puzzle.depth, puzzle.binary_label)
        if found != ("chain", prompt.depth, expected):
            raise AssertionError(f"{puzzle.id}: the solver finds {found}")

    for prompt in prompts:  # matched pairs: do they differ in one accused name only?
        if prompt.edit != "chain" or prompt.depth == MAX_DEPTH:
            continue
        for place in ((prompt.depth + 1, "chain"), (prompt.depth, "placebo")):
            partner = by_place.get((prompt.family, prompt.order, prompt.answer_format, *place))
            if partner is None:
                raise AssertionError(f"{prompt.puzzle.id}: its partner {place} is missing")
            changed = [
                (before, after)
                for before, after in zip(prompt.puzzle.statements, partner.puzzle.statements, strict=True)
                if before != after
            ]
            if len(changed) != 1 or changed[0][0][0] != changed[0][1][0]:
                raise AssertionError(f"{prompt.puzzle.id} and {partner.puzzle.id} differ in {changed}")


def show_step(prompts: Sequence[SweepPrompt], family: int = 0, depth: int = 1) -> str:
    """The texts behind one step (depth, depth + 1 and the placebo), changed line marked."""
    picked = {
        (p.depth, p.edit): p
        for p in prompts
        if p.family == family and p.order == prompts[0].order and p.answer_format == prompts[0].answer_format
    }
    base = picked[(depth, "chain")]
    blocks = []
    for title, prompt in (
        (f"Depth {depth}", base),
        (f"Depth {depth + 1}", picked[(depth + 1, "chain")]),
        (f"Placebo of depth {depth}", picked[(depth, "placebo")]),
    ):
        lines = [f"{title}: correct answer = {prompt.puzzle.binary_label}"]
        for before, (speaker, said) in zip(base.puzzle.statements, prompt.puzzle.statements):
            marker = "->" if (speaker, said) != before else "  "
            lines.append(f"  {marker} Witness {speaker} says that {said}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
