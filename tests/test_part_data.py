"""Reading, solving, writing and sampling puzzles."""

from collections import Counter

import pytest

from src.part_data import (
    assign_depth_bin,
    build_puzzle,
    depth_bin_order,
    render_part_prompt,
    sample_stratified,
    solve_grounded,
)


def test_solver_matches_every_dataset_label(all_puzzles):
    # The fixture loads with verify_labels=True, so a single mismatch would have stopped it.
    assert len(all_puzzles) == 3000
    assert Counter(p.shape for p in all_puzzles) == {"chain": 1499, "star_tree": 1501}


def test_solver_on_small_graphs():
    # C accuses B, B accuses A.
    status, height = solve_grounded(["A", "B", "C"], {"A": ["B"], "B": ["C"]})
    assert status == {"A": True, "B": False, "C": True}
    assert height == {"A": 2, "B": 1, "C": 0}
    # One believable accuser is enough, whatever the others are.
    status, _ = solve_grounded(["A", "B", "C", "D"], {"A": ["B", "D"], "B": ["C"]})
    assert status["A"] is False


def test_solver_handles_very_long_chains():
    n = 5000
    status, height = solve_grounded(["w0"], {f"w{i}": [f"w{i + 1}"] for i in range(n)})
    assert status["w0"] is True and height["w0"] == n


def test_solver_rejects_cycles():
    with pytest.raises(ValueError, match="Cycle"):
        solve_grounded(["A", "B"], {"A": ["B"], "B": ["A"]})


def test_written_prompts_are_identical_to_the_dataset(all_puzzles):
    clean = [p for p in all_puzzles if "  " not in p.binary_prompt]  # 19 have a stray double space
    assert len(clean) == 2981
    for puzzle in clean:
        assert (
            render_part_prompt(puzzle.attack_phrase, puzzle.statements, puzzle.claim) == puzzle.binary_prompt
        )


def test_silent_people_and_irrelevant_testimony():
    text = render_part_prompt(
        "a liar",
        [("Zoe", "the door is locked"), ("Adam", "Zoe is a liar"), ("Cora", "Nolan is a liar")],
        "the door is locked",
    )
    puzzle = build_puzzle("example", text)
    assert (puzzle.binary_label, puzzle.depth, puzzle.shape) == ("no", 1, "chain")
    assert puzzle.n_irrelevant == 2 and puzzle.is_ordered


def test_depth_bins():
    assert [assign_depth_bin(d) for d in (0, 1, 3, 4, 49, 50, 300)] == [
        "0",
        "1-3",
        "1-3",
        "4-6",
        "33-49",
        "50+",
        "50+",
    ]
    assert depth_bin_order()[:3] == ["0", "1-3", "4-6"]


def test_sample_is_balanced_and_repeatable(all_puzzles):
    options = dict(n_chains_per_depth=4, chain_depths=range(4, 14), n_stars_per_bin_label=4, seed=42)
    sample = sample_stratified(all_puzzles, **options)
    assert [p.id for p in sample] == [p.id for p in sample_stratified(all_puzzles, **options)]
    assert len({p.id for p in sample}) == len(sample)
    chains = [p for p in sample if p.shape == "chain"]
    assert set(Counter(p.depth for p in chains).values()) == {4}
    assert 0.4 < sum(p.is_ordered for p in sample) / len(sample) < 0.6
