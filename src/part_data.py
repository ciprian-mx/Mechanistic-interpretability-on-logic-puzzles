"""PART (Parameterized Argumentative Reasoning Task) parser, solver, and sampler.

Parses natural-language witness-testimony puzzles from JSONL files into explicit
directed attack graphs, computes exact grounded-semantics IN/OUT labels for every
argument, extracts graph topology features (depth, shape, parity, ordering,
irrelevant testimonies), and provides reproducible stratified sampling.
"""

from __future__ import annotations

import json
import random
import re
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import networkx as nx
import pandas as pd

DEPTH_BINS: list[tuple[int, int, str]] = [
    (0, 3, "1-3"),
    (4, 6, "4-6"),
    (7, 10, "7-10"),
    (11, 16, "11-16"),
    (17, 24, "17-24"),
    (25, 32, "25-32"),
    (33, 49, "33-49"),
    (50, 10**9, "50+"),
]


def assign_depth_bin(depth: int) -> str:
    """Map an integer graph depth to a readable ordered bin label."""
    if depth == 0:
        return "0"
    for lo, hi, label in DEPTH_BINS:
        if lo <= depth <= hi:
            return label
    return "50+"


def depth_bin_order() -> list[str]:
    """Return depth bin labels in ascending order for plotting."""
    return ["0"] + [label for _, _, label in DEPTH_BINS]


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
    dataset_binary: Optional[str]
    dataset_multi_label: Optional[list[str]]
    depth: int
    n_relevant: int
    n_total: int
    n_irrelevant: int
    has_irrelevant: bool
    root_in_degree: int
    shape: str
    is_ordered: bool
    chain_node_parity: Optional[str]
    depth_bin: str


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
    main_witness: Optional[str] = None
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
    """Compute exact grounded-semantics IN/OUT status and leaf-to-node height.

    Rule for acyclic attack graphs:
      - An unattacked argument (leaf) is IN (True) with height 0.
      - An argument is IN (True) iff ALL of its attackers are OUT (False).
      - Height is 1 + max(height of attackers).
    """
    status: dict[str, bool] = {}
    height: dict[str, int] = {}
    visiting: set[str] = set()

    def dfs(node: str) -> tuple[bool, int]:
        if node in status:
            return status[node], height[node]
        if node in visiting:
            raise ValueError(f"Cycle detected involving witness {node!r}")
        visiting.add(node)
        attackers = attackers_of.get(node, [])
        if not attackers:
            status[node] = True
            height[node] = 0
        else:
            att_statuses: list[bool] = []
            att_heights: list[int] = []
            for att in attackers:
                st, h = dfs(att)
                att_statuses.append(st)
                att_heights.append(h)
            status[node] = all(not s for s in att_statuses)
            height[node] = 1 + max(att_heights)
        visiting.remove(node)
        return status[node], height[node]

    for node in nodes:
        dfs(node)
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
    ordered_edges = sum(
        1 for a, t in rel_edges if t in pos and a in pos and pos[t] < pos[a]
    )
    is_ordered = first_is_root and (ordered_edges == len(rel_edges))

    depth = node_height[root]
    n_relevant = len(rel_nodes)
    n_total = len(nodes)
    n_irrelevant = n_total - n_relevant

    chain_node_parity: Optional[str] = None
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


def load_part_jsonl(
    path: str | Path,
    verify_labels: bool = True,
    limit: Optional[int] = None,
) -> list[ParsedPuzzle]:
    """Load and solve all PART puzzles from a JSONL file.

    When ``verify_labels=True``, asserts 100% agreement between the grounded
    semantics solver and any ground-truth ``binary`` / ``multi_label`` fields
    present in the file.
    """
    path = Path(path)
    puzzles: list[ParsedPuzzle] = []

    with path.open("r", encoding="utf-8") as fh:
        for idx, line in enumerate(fh):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            parsed = parse_part_prompt(row["binary_prompt"])
            node_status, node_height = solve_grounded(
                parsed["nodes"], parsed["attackers_of"]
            )
            topo = _analyze_relevant_component(
                root=parsed["main_witness"],
                nodes=parsed["nodes"],
                attacks=parsed["attacks"],
                attackers_of=parsed["attackers_of"],
                statements=parsed["statements"],
                node_height=node_height,
            )
            binary_label = "yes" if node_status[parsed["main_witness"]] else "no"
            dataset_binary = row.get("binary")
            dataset_multi_label = row.get("multi_label")

            if verify_labels and dataset_binary is not None:
                if binary_label != dataset_binary:
                    raise AssertionError(
                        f"Binary mismatch on {row['id']}: solver={binary_label}, "
                        f"dataset={dataset_binary}"
                    )
            if verify_labels and dataset_multi_label is not None:
                # PART multi_label evaluates testifying witnesses (speakers), excluding
                # silent targets mentioned only in irrelevant attack chains.
                speakers = {sp for sp, _ in parsed["statements"]}
                solved_in = sorted(u for u in speakers if node_status[u])
                if solved_in != sorted(dataset_multi_label):
                    raise AssertionError(
                        f"Multi-label mismatch on {row['id']}: "
                        f"solver={solved_in[:5]}, dataset={sorted(dataset_multi_label)[:5]}"
                    )

            puzzles.append(
                ParsedPuzzle(
                    id=row["id"],
                    binary_prompt=row["binary_prompt"],
                    multi_label_prompt=row.get("multi_label_prompt", ""),
                    attack_phrase=parsed["attack_phrase"],
                    claim=parsed["claim"],
                    main_witness=parsed["main_witness"],
                    statements=parsed["statements"],
                    nodes=parsed["nodes"],
                    attacks=parsed["attacks"],
                    attackers_of=parsed["attackers_of"],
                    node_status=node_status,
                    node_height=node_height,
                    node_dist_to_root=topo["node_dist_to_root"],
                    binary_label=binary_label,
                    dataset_binary=dataset_binary,
                    dataset_multi_label=dataset_multi_label,
                    depth=topo["depth"],
                    n_relevant=topo["n_relevant"],
                    n_total=topo["n_total"],
                    n_irrelevant=topo["n_irrelevant"],
                    has_irrelevant=topo["has_irrelevant"],
                    root_in_degree=topo["root_in_degree"],
                    shape=topo["shape"],
                    is_ordered=topo["is_ordered"],
                    chain_node_parity=topo["chain_node_parity"],
                    depth_bin=topo["depth_bin"],
                )
            )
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
    chain_depths: Optional[Iterable[int]] = None,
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

    def _pick_balanced_subconditions(
        pool: list[ParsedPuzzle], k: int
    ) -> list[ParsedPuzzle]:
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
        selected.extend(
            _pick_balanced_subconditions(stars_by_cell[key], n_stars_per_bin_label)
        )

    rng.shuffle(selected)
    return selected
