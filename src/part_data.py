"""Read, write, solve and sample PART witness puzzles.

A puzzle is a short text in which witnesses accuse each other. This module turns
that text into a graph (who accuses whom), solves the graph exactly (who is
believed), describes it (depth, shape, order, irrelevant testimony) and draws
balanced samples. ``render_part_prompt`` goes the other way, from facts to text.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import networkx as nx
import pandas as pd

DEPTH_BINS: list[tuple[int, int, str]] = [
    (0, 0, "0"),
    (1, 3, "1-3"),
    (4, 6, "4-6"),
    (7, 10, "7-10"),
    (11, 16, "11-16"),
    (17, 24, "17-24"),
    (25, 32, "25-32"),
    (33, 49, "33-49"),
    (50, 10**9, "50+"),
]


# The one wording used by all 3,000 training puzzles.
PROMPT_TEMPLATE = (
    "The following is a reasoning puzzle. Witnesses should always be believed\n"
    "unless there is believable testimony that they are {attack_phrase}. Now consider the\n"
    "following facts:\n\n"
    "{facts}\n\n"
    "Final question: can we believe that {claim}?\n"
    'End your answer with: "Answer: {answer_format}".'
)


def assign_depth_bin(depth: int) -> str:
    """Map a graph depth to its bin label, e.g. 5 -> "4-6"."""
    for lo, hi, label in DEPTH_BINS:
        if lo <= depth <= hi:
            return label
    raise ValueError(f"Depth must be 0 or more, got {depth}")


def depth_bin_order() -> list[str]:
    """Return the depth bin labels from shallow to deep, for plotting."""
    return [label for _, _, label in DEPTH_BINS]


@dataclass
class ParsedPuzzle:
    """Structured representation of a single PART argumentation puzzle."""

    id: str
    binary_prompt: str
    multi_label_prompt: str
    attack_phrase: str
    claim: str
    main_witness: str
    statements: list[tuple[str, str]]
    nodes: list[str]
    attacks: list[tuple[str, str]]
    attackers_of: dict[str, list[str]]
    node_status: dict[str, bool]
    node_height: dict[str, int]
    node_dist_to_root: dict[str, int]
    binary_label: str
    dataset_binary: str | None
    dataset_multi_label: list[str] | None
    depth: int
    n_relevant: int
    n_total: int
    n_irrelevant: int
    has_irrelevant: bool
    root_in_degree: int
    shape: str
    is_ordered: bool
    chain_node_parity: str | None
    depth_bin: str


def render_part_prompt(
    attack_phrase: str,
    statements: Iterable[tuple[str, str]],
    claim: str,
    answer_format: str = "yes or no",
) -> str:
    """Write a puzzle in the exact wording of the dataset.

    ``statements`` holds ``(speaker, what they say)`` pairs in reading order.
    """
    facts = "\n".join(f"Witness {speaker} says that {said}" for speaker, said in statements)
    return PROMPT_TEMPLATE.format(
        attack_phrase=attack_phrase, facts=facts, claim=claim, answer_format=answer_format
    )


def parse_part_prompt(binary_prompt: str) -> dict:
    """Parse a PART binary prompt into statements, attack edges, and root claim.

    Supports both standard statement style (``Witness X says that ...``) and
    inverted quote style (``"...", says witness X``) found in test set 3.
    """
    m_rule = re.search(
        r"unless there is believable testimony that they are ([^.\n]+)\.",
        binary_prompt,
    )
    if not m_rule:
        raise ValueError("Could not extract attack phrase from prompt header.")
    attack_phrase = m_rule.group(1).strip()

    parts = binary_prompt.split("following facts:\n\n", 1)
    if len(parts) != 2:
        raise ValueError("Prompt missing 'following facts:' section.")
    facts_str, q_str = parts[1].split("\n\nFinal question:", 1)
    lines = [line.strip() for line in facts_str.splitlines() if line.strip()]

    statements: list[tuple[str, str]] = []
    for line in lines:
        m_a = re.match(r"^Witness\s+(.+?)\s+says that\s+(.+)$", line)
        m_b = re.match(r'^"(.+?)",\s*says witness\s+(.+)$', line)
        if m_a:
            statements.append((m_a.group(1).strip(), m_a.group(2).strip()))
        elif m_b:
            statements.append((m_b.group(2).strip(), m_b.group(1).strip()))
        else:
            raise ValueError(f"Unrecognized statement format: {line!r}")

    q_line = q_str.strip().splitlines()[0].strip()
    m_q = re.search(r"believed? that (.+)\?$", q_line)
    if not m_q:
        raise ValueError(f"Could not extract claim from final question: {q_line!r}")
    claim = m_q.group(1).strip()

    suffix = f" is {attack_phrase}"
    nodes: set[str] = set()
    attackers_of: dict[str, list[str]] = defaultdict(list)
    attacks: list[tuple[str, str]] = []
    main_witness: str | None = None
    non_attack_stmts: list[tuple[str, str]] = []

    for speaker, stmt in statements:
        nodes.add(speaker)
        if stmt.endswith(suffix):
            target = stmt[: -len(suffix)].strip()
            nodes.add(target)
            attackers_of[target].append(speaker)
            attacks.append((speaker, target))
        else:
            non_attack_stmts.append((speaker, stmt))
            if stmt == claim:
                main_witness = speaker

    if main_witness is None and len(non_attack_stmts) == 1:
        main_witness = non_attack_stmts[0][0]
    if main_witness is None:
        raise ValueError(f"Could not identify main witness for claim: {claim!r}")

    return {
        "attack_phrase": attack_phrase,
        "claim": claim,
        "main_witness": main_witness,
        "statements": statements,
        "nodes": sorted(nodes),
        "attacks": attacks,
        "attackers_of": dict(attackers_of),
    }


def solve_grounded(
    nodes: Iterable[str],
    attackers_of: dict[str, list[str]],
) -> tuple[dict[str, bool], dict[str, int]]:
    """Decide who is believed (grounded semantics) and how deep each witness sits.

    Rules for attack graphs without cycles:
      - A witness nobody accuses is IN (believed, True) and has height 0.
      - Any other witness is IN only if ALL of their accusers are OUT.
      - Their height is 1 + the largest height among their accusers.

    The graph is solved from the unaccused witnesses upwards, one witness at a
    time, so chains of any length work (a recursive version stops at about 1,000).
    """
    targets_of: dict[str, list[str]] = defaultdict(list)
    unsolved_accusers: dict[str, int] = {node: 0 for node in nodes}
    for target, accusers in attackers_of.items():
        unsolved_accusers.setdefault(target, 0)
        for accuser in accusers:
            unsolved_accusers.setdefault(accuser, 0)
            targets_of[accuser].append(target)
            unsolved_accusers[target] += 1

    status: dict[str, bool] = {}
    height: dict[str, int] = {}
    ready = deque(node for node, count in unsolved_accusers.items() if count == 0)
    while ready:
        node = ready.popleft()
        accusers = attackers_of.get(node, [])
        status[node] = not any(status[a] for a in accusers)
        height[node] = 1 + max(height[a] for a in accusers) if accusers else 0
        for target in targets_of[node]:
            unsolved_accusers[target] -= 1
            if unsolved_accusers[target] == 0:
                ready.append(target)

    if len(status) < len(unsolved_accusers):
        stuck = sorted(set(unsolved_accusers) - set(status))
        raise ValueError(f"Cycle detected involving witnesses {stuck[:5]}")
    return status, height


def _analyze_relevant_component(
    root: str,
    nodes: list[str],
    attacks: list[tuple[str, str]],
    attackers_of: dict[str, list[str]],
    statements: list[tuple[str, str]],
    node_height: dict[str, int],
) -> dict:
    """Extract shape, relevant component distances, ordering, and noise metrics."""
    dist_to_root: dict[str, int] = {root: 0}
    queue = deque([root])
    while queue:
        curr = queue.popleft()
        for att in attackers_of.get(curr, []):
            if att not in dist_to_root:
                dist_to_root[att] = dist_to_root[curr] + 1
                queue.append(att)

    rel_nodes = set(dist_to_root.keys())
    root_in_deg = len(attackers_of.get(root, []))
    max_in_deg_rel = max((len(attackers_of.get(u, [])) for u in rel_nodes), default=0)
    non_root_max_in_deg = max(
        (len(attackers_of.get(u, [])) for u in rel_nodes if u != root),
        default=0,
    )

    if max_in_deg_rel <= 1:
        shape = "chain"
    elif non_root_max_in_deg <= 1:
        shape = "star_tree"
    else:
        shape = "general_tree"

    pos = {speaker: idx for idx, (speaker, _) in enumerate(statements)}
    first_is_root = bool(statements) and statements[0][0] == root
    rel_edges = [(a, t) for a, t in attacks if a in rel_nodes and t in rel_nodes]
    ordered_edges = sum(1 for a, t in rel_edges if t in pos and a in pos and pos[t] < pos[a])
    is_ordered = first_is_root and (ordered_edges == len(rel_edges))

    depth = node_height[root]
    n_relevant = len(rel_nodes)
    n_total = len(nodes)
    n_irrelevant = n_total - n_relevant

    chain_node_parity: str | None = None
    if shape == "chain":
        # A chain of depth d has n_relevant = d + 1 witnesses:
        #   even depth -> odd number of nodes -> answer "yes"
        #   odd depth  -> even number of nodes -> answer "no"
        chain_node_parity = "odd_nodes_yes" if (n_relevant % 2 == 1) else "even_nodes_no"

    return {
        "node_dist_to_root": dist_to_root,
        "depth": depth,
        "n_relevant": n_relevant,
        "n_total": n_total,
        "n_irrelevant": n_irrelevant,
        "has_irrelevant": n_irrelevant > 0,
        "root_in_degree": root_in_deg,
        "shape": shape,
        "is_ordered": is_ordered,
        "chain_node_parity": chain_node_parity,
        "depth_bin": assign_depth_bin(depth),
    }


def build_puzzle(
    puzzle_id: str,
    binary_prompt: str,
    multi_label_prompt: str = "",
    dataset_binary: str | None = None,
    dataset_multi_label: list[str] | None = None,
) -> ParsedPuzzle:
    """Parse one prompt, solve its attack graph and describe the graph."""
    parsed = parse_part_prompt(binary_prompt)
    status, height = solve_grounded(parsed["nodes"], parsed["attackers_of"])
    graph_facts = _analyze_relevant_component(
        root=parsed["main_witness"],
        nodes=parsed["nodes"],
        attacks=parsed["attacks"],
        attackers_of=parsed["attackers_of"],
        statements=parsed["statements"],
        node_height=height,
    )
    return ParsedPuzzle(
        id=puzzle_id,
        binary_prompt=binary_prompt,
        multi_label_prompt=multi_label_prompt,
        node_status=status,
        node_height=height,
        binary_label="yes" if status[parsed["main_witness"]] else "no",
        dataset_binary=dataset_binary,
        dataset_multi_label=dataset_multi_label,
        **parsed,
        **graph_facts,
    )


def _check_dataset_labels(puzzle: ParsedPuzzle) -> None:
    """Stop if our solver disagrees with a label that ships with the dataset."""
    if puzzle.dataset_binary is not None and puzzle.binary_label != puzzle.dataset_binary:
        raise AssertionError(
            f"Binary mismatch on {puzzle.id}: solver={puzzle.binary_label}, dataset={puzzle.dataset_binary}"
        )
    if puzzle.dataset_multi_label is not None:
        # The dataset lists believed *speakers*; people who are only talked about are left out.
        speakers = {speaker for speaker, _ in puzzle.statements}
        believed = sorted(name for name in speakers if puzzle.node_status[name])
        if believed != sorted(puzzle.dataset_multi_label):
            raise AssertionError(
                f"Multi-label mismatch on {puzzle.id}: solver={believed[:5]}, "
                f"dataset={sorted(puzzle.dataset_multi_label)[:5]}"
            )


def load_part_jsonl(
    path: str | Path,
    verify_labels: bool = True,
    limit: int | None = None,
) -> list[ParsedPuzzle]:
    """Load and solve the PART puzzles in a JSONL file.

    With ``verify_labels=True`` every puzzle that ships with labels must match
    our solver exactly, or loading stops.
    """
    puzzles: list[ParsedPuzzle] = []
    with Path(path).open("r", encoding="utf-8") as file:
        for line in islice(file, limit):
            row = json.loads(line)
            puzzle = build_puzzle(
                puzzle_id=row["id"],
                binary_prompt=row["binary_prompt"],
                multi_label_prompt=row.get("multi_label_prompt", ""),
                dataset_binary=row.get("binary"),
                dataset_multi_label=row.get("multi_label"),
            )
            if verify_labels:
                _check_dataset_labels(puzzle)
            puzzles.append(puzzle)
    return puzzles


def puzzles_to_dataframe(puzzles: list[ParsedPuzzle]) -> pd.DataFrame:
    """Convert a list of ``ParsedPuzzle`` instances into a metadata DataFrame."""
    return pd.DataFrame(
        [
            {
                "id": p.id,
                "binary_label": p.binary_label,
                "label_int": 1 if p.binary_label == "yes" else 0,
                "shape": p.shape,
                "depth": p.depth,
                "depth_bin": p.depth_bin,
                "n_relevant": p.n_relevant,
                "n_total": p.n_total,
                "n_irrelevant": p.n_irrelevant,
                "has_irrelevant": p.has_irrelevant,
                "root_in_degree": p.root_in_degree,
                "is_ordered": p.is_ordered,
                "chain_node_parity": p.chain_node_parity,
                "attack_phrase": p.attack_phrase,
                "main_witness": p.main_witness,
                "n_statements": len(p.statements),
            }
            for p in puzzles
        ]
    )


def puzzle_to_networkx(
    puzzle: ParsedPuzzle,
    relevant_only: bool = False,
) -> nx.DiGraph:
    """Build a NetworkX directed attack graph with IN/OUT and depth attributes."""
    graph = nx.DiGraph()
    rel_set = set(puzzle.node_dist_to_root.keys())
    nodes = [n for n in puzzle.nodes if (not relevant_only or n in rel_set)]
    for node in nodes:
        graph.add_node(
            node,
            status="IN" if puzzle.node_status[node] else "OUT",
            height=puzzle.node_height[node],
            dist_to_root=puzzle.node_dist_to_root.get(node, -1),
            is_main=(node == puzzle.main_witness),
            is_relevant=(node in rel_set),
        )
    for attacker, target in puzzle.attacks:
        if attacker in graph and target in graph:
            graph.add_edge(attacker, target)
    return graph


def sample_stratified(
    puzzles: list[ParsedPuzzle],
    n_chains_per_depth: int = 6,
    chain_depths: Iterable[int] | None = None,
    n_stars_per_bin_label: int = 12,
    max_star_depth: int = 32,
    seed: int = 42,
) -> list[ParsedPuzzle]:
    """Create a reproducible, balanced subset ideal for Logit Lens analysis.

    Sampling design:
      1. **Linear chains:** takes up to ``n_chains_per_depth`` puzzles at each
         requested depth (default: depths 4..35, spanning both even/yes and
         odd/no parities cleanly), balancing ``is_ordered`` and ``has_irrelevant``
         within each depth.
      2. **Star trees:** takes up to ``n_stars_per_bin_label`` puzzles per
         ``(depth_bin, binary_label)`` cell up to ``max_star_depth``, balancing
         ``is_ordered`` and ``has_irrelevant`` within each cell.

    This ensures crisp depth-by-depth chain parity plots while also giving
    strong statistical power for chain vs. star-tree, ordered vs. shuffled,
    and clean vs. noisy comparisons.
    """
    rng = random.Random(seed)
    if chain_depths is None:
        # Cover every exact depth 4..20 plus every pair (even+odd) up to 35
        chain_depths_set = set(range(4, 21)) | {22, 23, 26, 27, 30, 31, 34, 35}
    else:
        chain_depths_set = set(chain_depths)

    def _pick_balanced_subconditions(pool: list[ParsedPuzzle], k: int) -> list[ParsedPuzzle]:
        if len(pool) <= k:
            out = list(pool)
            rng.shuffle(out)
            return out
        # Round-robin across (is_ordered, has_irrelevant) buckets for balance
        buckets: dict[tuple[bool, bool], list[ParsedPuzzle]] = defaultdict(list)
        for item in pool:
            buckets[(item.is_ordered, item.has_irrelevant)].append(item)
        for items in buckets.values():
            rng.shuffle(items)
        keys = sorted(buckets.keys())
        rng.shuffle(keys)
        picked: list[ParsedPuzzle] = []
        while len(picked) < k and any(buckets.values()):
            for key in keys:
                if buckets[key] and len(picked) < k:
                    picked.append(buckets[key].pop())
        return picked

    selected: list[ParsedPuzzle] = []

    # 1. Chains by exact depth
    chains_by_depth: dict[int, list[ParsedPuzzle]] = defaultdict(list)
    for p in puzzles:
        if p.shape == "chain" and p.depth in chain_depths_set:
            chains_by_depth[p.depth].append(p)
    for d in sorted(chains_by_depth.keys()):
        selected.extend(_pick_balanced_subconditions(chains_by_depth[d], n_chains_per_depth))

    # 2. Star trees by (depth_bin, binary_label)
    stars_by_cell: dict[tuple[str, str], list[ParsedPuzzle]] = defaultdict(list)
    for p in puzzles:
        if p.shape == "star_tree" and p.depth <= max_star_depth:
            stars_by_cell[(p.depth_bin, p.binary_label)].append(p)
    for key in sorted(stars_by_cell.keys()):
        selected.extend(_pick_balanced_subconditions(stars_by_cell[key], n_stars_per_bin_label))

    rng.shuffle(selected)
    return selected
