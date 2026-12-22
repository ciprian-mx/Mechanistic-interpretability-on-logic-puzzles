"""Figures of Experiment 01 (logit lens and tuned lens).

Every figure uses the AUC to say what a layer "knows": 50% is a coin flip, 100% is
perfect. See ``stats_utils`` for why accuracy at a fixed threshold is misleading here.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from .logit_lens import TokenGrid, auc_by_depth, auc_by_layer, gap_by_layer
from .part_data import ParsedPuzzle, depth_bin_order, puzzle_to_networkx
from .stats_utils import auc, bootstrap_ci, macro_f1
from .viz_common import PALETTE, cell_text, layer_axis, mark_full_attention, percent_heatmap, use_style

SHAPES = (("chain", "Chains", "o"), ("star_tree", "Star trees", "s"))
TARGET_NAMES = {"own answer": "the model's own answer", "correct answer": "the correct answer"}


def _draw_attack_graph(ax: plt.Axes, puzzle: ParsedPuzzle) -> None:
    """Draw who accuses whom; the main witness is on the right with a black ring."""
    graph = puzzle_to_networkx(puzzle, relevant_only=True)
    distance = puzzle.node_dist_to_root
    accuses = {accuser: accused for accuser, accused in graph.edges}
    position = {puzzle.main_witness: (0.0, 0.0)}
    for column in range(1, max(distance.values()) + 1):
        # Place accusers in the order of the people they accuse, so arrows do not cross.
        names = [name for name in sorted(graph.nodes) if distance[name] == column]
        names.sort(key=lambda name: position[accuses[name]][1])
        for i, name in enumerate(names):
            position[name] = (-float(column), 1.2 * (i - (len(names) - 1) / 2))
    nx.draw_networkx_edges(graph, position, ax=ax, node_size=900, arrowsize=14, edge_color="#555555")
    nx.draw_networkx_nodes(
        graph,
        position,
        ax=ax,
        node_size=900,
        node_color=[PALETTE["yes" if puzzle.node_status[name] else "no"] for name in graph.nodes],
        edgecolors=["black" if name == puzzle.main_witness else "white" for name in graph.nodes],
        linewidths=2,
    )
    nx.draw_networkx_labels(
        graph, position, {name: name[:8] for name in graph.nodes}, ax=ax, font_size=7.5, font_color="white"
    )
    ax.set_title(f"{puzzle.id}: depth {puzzle.depth}, correct answer {puzzle.binary_label}")
    ax.margins(0.12)
    ax.axis("off")


def plot_dataset_overview(puzzles: Sequence[ParsedPuzzle], meta: pd.DataFrame) -> plt.Figure:
    """Figure 1: which puzzles are in the sample, with one chain and one star tree drawn."""
    use_style()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
    ax = axes[0, 0]
    bins = np.arange(0, meta["depth"].max() + 3, 2)
    groups = [(label, meta.loc[meta["shape"] == shape, "depth"], shape) for shape, label, _ in SHAPES]
    ax.hist(
        [depths for _, depths, _ in groups],
        bins=bins,
        stacked=True,
        color=[PALETTE[shape] for *_, shape in groups],
        label=[f"{label} (n={len(depths)})" for label, depths, _ in groups],
        edgecolor="white",
    )
    ax.set(xlabel="Depth of the attack graph", ylabel="Puzzles", title="Depths in the sample")
    ax.legend()

    ax = axes[0, 1]
    columns = {
        "correct answer is yes": "label_int",
        "main witness first": "is_ordered",
        "irrelevant testimony": "has_irrelevant",
    }
    for i, (shape, label, _) in enumerate(SHAPES):
        inside = meta[meta["shape"] == shape]
        shares = [100 * inside[column].mean() for column in columns.values()]
        ax.bar(np.arange(3) + (i - 0.5) * 0.38, shares, 0.36, color=PALETTE[shape], label=label)
    ax.axhline(50, color=PALETTE["chance"], linestyle=":")
    ax.set_xticks(range(3), list(columns))
    ax.set(ylim=(0, 100), ylabel="Share of puzzles (%)", title="Balance of the sample")
    ax.legend(ncol=2)

    for ax, (shape, *_) in zip(axes[1], SHAPES):
        options = [p for p in puzzles if p.shape == shape and p.depth > 1]
        if options:
            _draw_attack_graph(ax, min(options, key=lambda p: (p.n_relevant, p.depth, p.id)))
        else:
            ax.axis("off")
    fig.legend(
        handles=[
            mpatches.Patch(color=PALETTE["yes"], label="believed"),
            mpatches.Patch(color=PALETTE["no"], label="not believed"),
            mpatches.Patch(facecolor="white", edgecolor="black", linewidth=2, label="main witness"),
        ],
        loc="outside lower center",
        ncol=3,
    )
    return fig


def _bar_with_ci(ax: plt.Axes, x: float, values: pd.Series, color: str, label: str | None = None) -> None:
    """One percentage bar with its 95% bootstrap interval and its value on top."""
    mean, low, high = (100 * v for v in bootstrap_ci(values))
    ax.bar(x, mean, 0.36, color=color, label=label)
    ax.errorbar(x, mean, [[mean - low], [high - mean]], color="black", capsize=3, linewidth=1)
    ax.text(x, high + 2, f"{mean:.0f}%", ha="center", va="bottom", fontsize=9)


def plot_answers(summary: pd.DataFrame, model_id: str) -> plt.Figure:
    """Figure 2: how good the quick answers are, and what they depend on."""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax = axes[0]
    bins = [b for b in depth_bin_order() if (summary["depth_bin"] == b).any()]
    for i, (shape, label, marker) in enumerate(SHAPES):
        inside = summary[summary["shape"] == shape]
        points = [
            (bins.index(b) + (i - 0.5) * 0.12, *bootstrap_ci(rows["final_correct"]))
            for b, rows in inside.groupby("depth_bin")
            if len(rows) >= 5
        ]
        if points:
            x, mean, low, high = np.array(sorted(points)).T
            ax.errorbar(
                x,
                100 * mean,
                100 * np.array([mean - low, high - mean]),
                fmt=f"-{marker}",
                capsize=3,
                color=PALETTE[shape],
                label=label,
            )
    ax.axhline(50, color=PALETTE["chance"], linestyle="--", label="coin flip")
    ax.set_xticks(range(len(bins)), bins)
    ax.set(ylim=(0, 105), xlabel="Depth", ylabel="Correct (%)", title="Accuracy by depth")
    ax.legend()

    ax = axes[1]
    for i, answer in enumerate(("yes", "no")):
        for x, (shape, *_) in enumerate(SHAPES):
            rows = summary[(summary["shape"] == shape) & (summary["binary_label"] == answer)]
            if len(rows):
                _bar_with_ci(
                    ax,
                    x + (i - 0.5) * 0.38,
                    rows["final_pred_int"],
                    PALETTE[answer],
                    f"correct answer: {answer}" if x == 0 else None,
                )
    ax.set_xticks(range(2), [label for _, label, _ in SHAPES])
    ax.set(ylim=(0, 105), ylabel='Model says "yes" (%)', title="Does the answer follow the truth?")
    ax.legend()

    ax = axes[2]
    conditions = [
        ("main witness\nfirst", summary["is_ordered"]),
        ("shuffled", ~summary["is_ordered"]),
        ("no irrelevant\ntestimony", ~summary["has_irrelevant"]),
        ("with irrelevant\ntestimony", summary["has_irrelevant"]),
    ]
    for x, (_, rows) in enumerate(conditions):
        if rows.any():
            _bar_with_ci(ax, x, summary.loc[rows, "final_pred_int"], PALETTE["linear_attention"])
    ax.set_xticks(range(4), [label for label, _ in conditions])
    ax.set(ylim=(0, 105), ylabel='Model says "yes" (%)', title="What moves the answer?")

    accuracy = 100 * summary["final_correct"].mean()
    f1 = 100 * macro_f1(summary["label_int"], summary["final_pred_int"])
    fig.suptitle(f"{model_id}, quick answers: {accuracy:.1f}% correct, macro-F1 {f1:.1f}%, n={len(summary)}")
    return fig


def _auc_line(ax: plt.Axes, scores: pd.DataFrame, color: str, label: str, style: str = "-") -> None:
    ax.plot(scores["layer"], 100 * scores["auc"], color=color, linestyle=style, linewidth=2, label=label)
    ax.fill_between(
        scores["layer"], 100 * scores["low"], 100 * scores["high"], color=color, alpha=0.15, linewidth=0
    )


def _auc_axis(ax: plt.Axes, n_layers: int, full_layers: Sequence[int]) -> None:
    mark_full_attention(ax, full_layers)
    ax.axhline(50, color=PALETTE["chance"], linestyle=":")
    layer_axis(ax, n_layers)
    ax.set(ylim=(30, 102), ylabel="AUC (%, 50 = coin flip)")


def plot_layer_curves(
    per_layer: pd.DataFrame, summary: pd.DataFrame, full_layers: Sequence[int], lens_name: str = "Plain"
) -> plt.Figure:
    """Figure 3: the shared swing of the gap, and what the gap can really tell apart."""
    use_style()
    gaps = gap_by_layer(per_layer, summary)
    layers = np.array(gaps.columns)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    ax = axes[0]
    mark_full_attention(ax, full_layers, label=True)
    for answer in ("yes", "no"):
        inside = gaps[(summary["final_pred"] == answer).to_numpy()]
        if len(inside) < 2:
            continue
        mean, margin = inside.mean(), 1.96 * inside.sem()
        ax.plot(
            layers,
            mean,
            color=PALETTE[answer],
            linewidth=2,
            label=f'finally says "{answer}" (n={len(inside)})',
        )
        ax.fill_between(layers, mean - margin, mean + margin, color=PALETTE[answer], alpha=0.2, linewidth=0)
    ax.axhline(0, color="black", linewidth=0.8)
    layer_axis(ax, len(layers))
    ax.set(ylabel='Gap: logit("yes") − logit("no")', title="All puzzles swing together")
    ax.legend()

    ax = axes[1]
    _auc_axis(ax, len(layers), full_layers)
    for target in ("own answer", "correct answer"):
        _auc_line(ax, auc_by_layer(per_layer, summary, target), PALETTE[target], TARGET_NAMES[target])
    ax.set_title("What the gap can tell apart (95% interval)")
    ax.legend(loc="upper left")

    ax = axes[2]
    mark_full_attention(ax, full_layers)
    mass = per_layer[per_layer["layer"] >= 0].groupby("layer")["p_answer_mass"].mean()
    ax.plot(mass.index, 100 * mass, color=PALETTE["own answer"], linewidth=2)
    layer_axis(ax, len(layers))
    ax.set(
        ylim=(0, 102),
        ylabel="Chance given to any yes/no word (%)",
        title="When the lens starts to read yes or no",
    )
    fig.suptitle(f"{lens_name} lens at the answer position")
    return fig


def plot_depth_by_layer(
    per_layer: pd.DataFrame, summary: pd.DataFrame, lens_name: str = "Plain"
) -> plt.Figure:
    """Figure 4: does the answer appear later for deeper puzzles?

    A staircase (deeper rows turning blue further right) would support step-by-step
    reasoning. Grey rows have fewer than five puzzles of one kind.
    """
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4), sharey=True)
    for ax, target in zip(axes, ("own answer", "correct answer")):
        scores = auc_by_depth(per_layer, summary, target)
        image = percent_heatmap(ax, 100 * scores.to_numpy(), scores.index)
        layer_axis(ax, scores.shape[1])
        ax.set_title(f"Predicting {TARGET_NAMES[target]}")
    axes[0].set_ylabel("Depth")
    fig.colorbar(image, ax=axes, label="AUC (%, 50 = coin flip)", shrink=0.9)
    fig.suptitle(f"{lens_name} lens: depth × layer")
    return fig


def plot_layer_contributions(contributions: pd.DataFrame, lens_name: str = "Plain") -> plt.Figure:
    """Figure 5: a big shared shift is not the same as adding information."""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.4))
    is_full = contributions["layer_type"].str.contains("full")
    colors = np.where(is_full, PALETTE["full_attention"], PALETTE["linear_attention"])
    axes[0].bar(contributions["layer"], contributions["shared_shift"], color=colors)
    axes[0].set(ylabel="Change of the average gap (logits)", title="Shift shared by all puzzles")
    gain = 100 * contributions["auc_gain"]
    axes[1].bar(contributions["layer"], gain, color=colors)
    axes[1].errorbar(
        contributions["layer"],
        gain,
        [gain - 100 * contributions["low"], 100 * contributions["high"] - gain],
        fmt="none",
        color="black",
        linewidth=0.8,
        capsize=2,
    )
    axes[1].set(
        ylabel="Gain in AUC (points)", title="Information gained about the model's own answer (95% interval)"
    )
    for ax in axes:
        ax.axhline(0, color="black", linewidth=0.8)
        layer_axis(ax, int(contributions["layer"].max()) + 1)
    axes[0].legend(
        handles=[
            mpatches.Patch(color=PALETTE["full_attention"], label="full attention"),
            mpatches.Patch(color=PALETTE["linear_attention"], label="Gated DeltaNet"),
        ]
    )
    fig.suptitle(f"{lens_name} lens: what each layer adds")
    return fig


def plot_condition_curves(
    per_layer: pd.DataFrame, summary: pd.DataFrame, full_layers: Sequence[int]
) -> plt.Figure:
    """Figure 6: is the correct answer readable in any kind of puzzle?"""
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), sharey=True)
    splits = [
        ("shape", {"chain": "chains", "star_tree": "star trees"}),
        ("is_ordered", {True: "main witness first", False: "shuffled"}),
        ("has_irrelevant", {False: "no irrelevant testimony", True: "with irrelevant testimony"}),
    ]
    gaps = gap_by_layer(per_layer, summary).to_numpy()
    for ax, (column, names) in zip(axes, splits):
        _auc_axis(ax, gaps.shape[1], full_layers)
        for (value, name), color in zip(names.items(), (PALETTE["chain"], PALETTE["no"])):
            inside = (summary[column] == value).to_numpy()
            if inside.sum() >= 10:
                scores = auc(gaps[inside], summary["label_int"].to_numpy()[inside])
                ax.plot(100 * scores, color=color, linewidth=2, label=f"{name} (n={inside.sum()})")
        ax.legend(loc="upper left")
    fig.suptitle("Predicting the correct answer, by kind of puzzle")
    return fig


def plot_token_grids(
    grids: Sequence[TokenGrid], full_layers: Sequence[int], layer_step: int = 2
) -> plt.Figure:
    """Figure 7: the top word at every layer (rows) and prompt token (columns).

    Colour shows the yes/no gap. The boxed column is the answer position.
    """
    use_style()
    n_layers, n_tokens = grids[0].gap.shape
    shown = sorted({*range(0, n_layers, layer_step), *full_layers, n_layers - 1})
    fig, axes = plt.subplots(
        1,
        len(grids),
        squeeze=False,
        sharey=True,
        figsize=(max(9, 0.62 * n_tokens) * len(grids), 0.36 * len(shown) + 2),
    )
    for ax, grid in zip(axes[0], grids):
        gap = grid.gap[shown]
        limit = max(float(np.percentile(np.abs(gap), 97)), 2.0)
        image = ax.imshow(gap, aspect="auto", cmap="BrBG", vmin=-limit, vmax=limit)
        for row, layer in enumerate(shown):
            for column in range(n_tokens):
                ax.text(
                    column,
                    row,
                    cell_text(grid.top_tokens[layer][column], 7),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if abs(gap[row, column]) > 0.65 * limit else "black",
                )
        ax.add_patch(mpatches.Rectangle((n_tokens - 1.5, -0.5), 1, len(shown), fill=False, linewidth=2))
        ax.set_xticks(
            range(n_tokens),
            [cell_text(t, 12) for t in grid.prompt_tokens],
            rotation=50,
            ha="right",
            fontsize=8,
        )
        ax.set_yticks(
            range(len(shown)),
            [f"L{layer}{'*' if layer in full_layers else ''}" for layer in shown],
            fontsize=8,
        )
        ax.set_title(
            f"{grid.lens_name} lens, {grid.puzzle.id} (depth {grid.puzzle.depth}): "
            f"correct {grid.puzzle.binary_label}, model {grid.final_answer}"
        )
        fig.colorbar(image, ax=ax, label='brown = "no", green = "yes"', fraction=0.03, pad=0.01)
    axes[0, 0].set_ylabel("Layer (* = full attention)")
    return fig


def plot_tuned_lens_fit(
    scores: pd.DataFrame, per_layer_by_lens: Mapping[str, pd.DataFrame], full_layers: Sequence[int]
) -> plt.Figure:
    """Figure 8: does the trained map beat the bias-only control on unseen tokens?"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4))
    styles = {name: style for name, style in zip(per_layer_by_lens, (":", "--", "-"))}
    first = scores[scores["lens"] == scores["lens"].iloc[0]]
    ax = axes[0]
    ax.plot(first["layer"], first["val_kl_plain"], color="black", linestyle=":", label="Plain")
    for name, rows in scores.groupby("lens", sort=False):
        ax.plot(rows["layer"], rows["val_kl"], color="black", linestyle=styles.get(name, "-"), label=name)
    ax.set_title("Unseen puzzles, all kinds of tokens")
    for name, table in per_layer_by_lens.items():
        kl = table[table["layer"] >= 0].groupby("layer")["kl_to_final"].mean()
        axes[1].plot(kl.index, kl, color="black", linestyle=styles[name], label=name)
    axes[1].set_title("Evaluation puzzles, answer position only")
    for ax in axes:
        mark_full_attention(ax, full_layers)
        layer_axis(ax, int(first["layer"].max()) + 2)
        ax.set_ylabel("Distance to the final output (KL, nats)")
        ax.set_ylim(bottom=0)
        ax.legend()
    return fig


def plot_lens_comparison(
    per_layer_by_lens: Mapping[str, pd.DataFrame], summary: pd.DataFrame, full_layers: Sequence[int]
) -> plt.Figure:
    """Figure 9: which lens sees the model's own answer earliest, and does any see the correct one?"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)
    n_layers = 1 + max(int(table["layer"].max()) for table in per_layer_by_lens.values())
    for ax, target in zip(axes, ("own answer", "correct answer")):
        _auc_axis(ax, n_layers, full_layers)
        for (name, table), style in zip(per_layer_by_lens.items(), (":", "--", "-")):
            scores = auc_by_layer(table, summary, target, n_boot=300)
            ax.plot(
                scores["layer"],
                100 * scores["auc"],
                color=PALETTE[target],
                linestyle=style,
                linewidth=2,
                label=name,
            )
        ax.set_title(f"Predicting {TARGET_NAMES[target]}")
        ax.legend(loc="upper left")
    return fig
