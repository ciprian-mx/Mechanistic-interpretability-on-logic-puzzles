"""Figures of Experiment 02 (depth sweep).

All heatmaps show the same score: the share of matched pairs that move the right way
(50% = coin flip, blue = right, red = wrong). A dot marks a cell that stays significant,
in either direction, after correcting for all cells that were tested together.

How to read them: the right direction changes from row to row. So rows that alternate
between blue and red mean a push that always goes one way. Only neighbouring rows that are
both blue mean logic.
"""

from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .sweep_analysis import STEPS, yes_rates
from .viz_common import (
    PALETTE,
    cell_text,
    layer_axis,
    legend_below,
    mark_full_attention,
    percent_heatmap,
    use_style,
)

ORDER_COLORS = {"main first": "#2b5c8f", "main last": "#c2217c", "shuffled": "#6b6b6b"}
ORDER_MARKERS = {"main first": "o", "main last": "s", "shuffled": "^"}


def _yes_axis(ax: plt.Axes, depths: Sequence[int]) -> None:
    """Axis for "yes" rates, with a mark where the correct answer is yes or no."""
    ax.scatter(
        depths,
        [100 if d % 2 == 0 else 0 for d in depths],
        marker="_",
        s=500,
        color="#1b9e77",
        linewidth=3,
        label="correct answer",
    )
    ax.set_xticks(list(depths))
    ax.set(ylim=(-4, 104), xlabel="Depth of the chain", ylabel='Model says "yes" (%)')


def plot_answers_by_depth(table: pd.DataFrame, steps: pd.DataFrame, model_id: str) -> plt.Figure:
    """Figure 1: does the quick answer follow the chain?

    Reasoning would make the "yes" rate jump up and down with every accuser. A flat line
    is a habit; high at 0 and low from 1 on is a one-hop check.
    """
    use_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, by, title in (
        (axes[0], "order", "By order of the sentences"),
        (axes[2], "answer_format", "By wording of the last line"),
    ):
        rates = yes_rates(table, by)
        _yes_axis(ax, rates.columns)
        for number, (name, rate) in enumerate(rates.iterrows()):
            color = ORDER_COLORS.get(name, ("#2b5c8f", "#d95f02")[number % 2])
            label = name if by == "order" else f'"Answer: {name}"'
            ax.plot(
                rate.index, rate, color=color, marker=ORDER_MARKERS.get(name, "o"), linewidth=2, label=label
            )
        ax.set_title(title)
        legend_below(ax, columns=2)

    ax = axes[1]
    x = np.arange(len(steps))
    ax.axhline(50, color=PALETTE["chance"], linestyle="--")
    ax.vlines(x, steps["low"], steps["high"], color="black", linewidth=1.2)
    colors = np.select([steps["follows"], steps["wrong_way"]], ["#2166ac", "#b2182b"], "#bdbdbd")
    ax.scatter(x, steps["right_way"], s=70, c=colors, edgecolor="black", zorder=3)
    for color, name in (("#2166ac", "right way"), ("#b2182b", "wrong way"), ("#bdbdbd", "no clear movement")):
        ax.scatter([], [], s=70, color=color, edgecolor="black", label=name)
    ax.set_xticks(x, steps["step"])
    ax.set(
        ylim=(0, 104),
        xlim=(-0.5, len(steps) - 0.5),
        xlabel="Step (one more accuser)",
        ylabel="Pairs that move the right way (%)",
        title="Does one more accuser move the answer?",
    )
    legend_below(ax)
    fig.suptitle(f"{model_id}: quick answers on matched chains ({table['family'].nunique()} families)")
    return fig


def plot_story_weight(
    story: pd.DataFrame, control: pd.DataFrame | None = None, by_layer: pd.DataFrame | None = None
) -> plt.Figure:
    """Figure 2: does the story count less once its witness is accused?

    Left: how much of the story's own lean is left in the answer. The signs on top show where
    the logic would move the blue point, seen from the grey one (= means nowhere). A sign is
    blue if this clearly happened, red if something else clearly happened, and grey if there
    was no clear change. The first column is the control: a harmless remark instead of an
    accusation. Right: the same change, read by each lens at each layer, for the first two steps.
    """
    use_style()
    n_panels = 1 if by_layer is None else 3
    widths = [1.4, 1, 1][:n_panels]
    fig, axes = plt.subplots(
        1, n_panels, figsize=(6.5 + 4.6 * (n_panels - 1), 4.8), squeeze=False, width_ratios=widths
    )
    ax = axes[0, 0]
    if control is not None:
        remark = control.loc[["harmless remark"]]
        changed = remark["lost_p"] < 0.05
        remark = remark.assign(step="harmless\nremark", should="stay", follows=False, wrong_way=changed)
        story = pd.concat([remark, story], ignore_index=True)
        ax.axvline(0.5, color=PALETTE["chance"], linewidth=1, linestyle=":")
    x = np.arange(len(story))
    for shift, name, color, marker, label in (
        (-0.12, "placebo", "#8c8c8c", "o", "the new sentence is about an irrelevant speaker"),
        (0.12, "deeper", "#2166ac", "s", "the new sentence is about the chain"),
    ):
        ax.vlines(x + shift, story[f"{name}_low"], story[f"{name}_high"], color=color, linewidth=1.4)
        ax.scatter(
            x + shift, story[name], s=60, color=color, marker=marker, edgecolor="black", zorder=3, label=label
        )
    top = max(1.0, story[["placebo_high", "deeper_high"]].to_numpy().max()) + 0.12
    colors = np.select([story["follows"], story["wrong_way"]], ["#2166ac", "#b2182b"], "#a6a6a6")
    for place, should, color in zip(x, story["should"], colors):
        sign = {"fall": "↓", "recover": "↑", "stay": "="}[should]
        ax.text(place, top, sign, ha="center", va="center", fontsize=16, weight="bold", color=color)
    ax.axhline(0, color=PALETTE["chance"], linewidth=1)
    ax.set_xticks(x, story["step"])
    ax.set(
        ylim=(min(0.0, story[["placebo_low", "deeper_low"]].to_numpy().min()) - 0.08, top + 0.1),
        xlim=(-0.5, len(story) - 0.5),
        xlabel="Step (one more accuser)",
        ylabel="Share of the story's own lean that is left",
        title="In the answer. On top: where the logic moves blue",
    )
    legend_below(ax, columns=1, gap=0.16 if control is None else 0.22)
    if by_layer is not None:
        colors = ("#6b6b6b", "#2b5c8f", "#c2217c", "#d95f02")
        axes[0, 2].sharey(axes[0, 1])  # one scale, so that a tiny change looks tiny
        for ax, step in zip(axes[0, 1:], STEPS):
            for (lens, rows), color in zip(
                by_layer[by_layer["step"] == step].groupby("lens", sort=False), colors
            ):
                ax.plot(rows["layer"], rows["change"], color=color, linewidth=2, label=f"{lens} lens")
                clear = rows[rows["significant"]]
                ax.scatter(clear["layer"], clear["change"], s=26, color=color, edgecolor="black", zorder=3)
            ax.axhline(0, color=PALETTE["chance"], linestyle="--")
            layer_axis(ax, by_layer["layer"].nunique())
            ax.set(title=f"Step {step}, layer by layer", ylabel="Change (above 0 = the right way)")
            legend_below(ax)
    fig.suptitle("Does the story count less once its witness is accused?")
    return fig


def plot_accusation(
    positions: pd.DataFrame, accusations: pd.DataFrame, full_layers: Sequence[int] | None = None
) -> plt.Figure:
    """Figure 2b: does the accusation itself count, and from which layer on?

    All panels show how much of the story's lean is lost, after an accusation against the main
    witness and after a harmless remark about him. Left: in the answer, for sentences that come
    after or before the main witness's own, with 95% intervals. Right: layer by layer, for
    sentences that come after. The band is the 95% interval of the gap between the two lines:
    where the dashed line leaves it, the two differ. Dots mark layers where this also holds
    after correcting for all layers.
    """
    use_style()
    blue, grey = "#2166ac", "#6b6b6b"
    readable = accusations.dropna(subset="accusation")
    lenses = list(accusations["lens"].unique())
    fig, axes = plt.subplots(
        1,
        1 + len(lenses),
        figsize=(3.4 + 4.0 * len(lenses), 4.6),
        sharey=True,
        width_ratios=[0.85] + [1] * len(lenses),
    )
    places = {"after": 0, "before": 1}
    for name, shift, color, marker in (
        ("accusation", 0.12, blue, "s"),
        ("harmless remark", -0.12, grey, "o"),
    ):
        rows = positions[positions["sentence"] == name]
        x = rows["accuser"].map(places) + shift
        axes[0].vlines(x, 100 * rows["lost_low"], 100 * rows["lost_high"], color=color, linewidth=1.6)
        axes[0].scatter(x, 100 * rows["lost"], s=60, color=color, marker=marker, edgecolor="black", zorder=3)
    axes[0].set_xticks([0, 1], ["after the\ntestimony", "before the\ntestimony"])
    axes[0].set(
        xlim=(-0.5, 1.5),
        xlabel="Where the new sentence stands",
        ylabel="Share of the story's lean that is lost (%)",
        title="In the answer",
    )
    axes[0].axhline(0, color=PALETTE["chance"], linewidth=1)
    for ax, lens in zip(axes[1:], lenses):
        rows = readable[readable["lens"] == lens]
        layers, remark = rows["layer"], 100 * rows["remark"]
        low, high = (remark + 100 * rows[f"difference_{end}"] for end in ("low", "high"))
        ax.fill_between(
            layers, low, high, color=blue, alpha=0.15, linewidth=0, label="95% interval of the gap"
        )
        ax.plot(
            layers,
            remark,
            color=grey,
            linestyle="--",
            linewidth=2,
            label="a harmless remark about the main witness",
        )
        ax.plot(layers, 100 * rows["accusation"], color=blue, linewidth=2, label="an accusation against him")
        clear = rows[rows["counts"]]
        ax.scatter(
            clear["layer"],
            100 * clear["accusation"],
            s=30,
            color=blue,
            edgecolor="black",
            zorder=3,
            label="the accusation takes clearly more",
        )
        ax.axhline(0, color=PALETTE["chance"], linewidth=1)
        if full_layers is not None:
            mark_full_attention(ax, full_layers, label=True)
        n_layers = accusations["layer"].max() + 1
        layer_axis(ax, n_layers)
        ax.set_xlim(max(readable["layer"].min(), 1) - 1, n_layers - 0.5)
        ax.set_title(f"{lens} lens, sentence after the testimony")
    fig.legend(*axes[-1].get_legend_handles_labels(), loc="outside lower center", ncols=5)
    fig.suptitle("Does the accusation itself count, and from which layer on?")
    return fig


def _grid(table: pd.DataFrame, rows: str, columns: str, value: str) -> np.ndarray:
    wide = table.pivot(index=rows, columns=columns, values=value)
    return wide.reindex(index=table[rows].drop_duplicates()).to_numpy()


def plot_steps_by_layer(
    layers: pd.DataFrame, title: str = "Lens readings at the answer position"
) -> plt.Figure:
    """Figure 3: at which layer does each step appear? One panel per lens.

    Step-by-step reasoning would show a staircase: each step turns blue further right.
    """
    use_style()
    lenses = list(layers["lens"].unique())
    fig, axes = plt.subplots(
        len(lenses), 1, figsize=(12, 2.3 * len(lenses) + 0.8), sharex=True, squeeze=False
    )
    for ax, lens in zip(axes[:, 0], lenses):
        panel = layers[layers["lens"] == lens]
        image = percent_heatmap(
            ax,
            _grid(panel, "step", "layer", "right_way"),
            STEPS,
            _grid(panel, "step", "layer", "significant").astype(bool),
        )
        layer_axis(ax, panel["layer"].nunique())
        ax.set(title=f"{lens} lens", ylabel="Step")
    for ax in axes[:-1, 0]:
        ax.set_xlabel("")
    fig.colorbar(image, ax=axes, label="Pairs that move the right way (%)", shrink=0.8)
    fig.suptitle(title)
    return fig


def plot_tail_maps(maps: Sequence[pd.DataFrame], tail_tokens: Sequence[str]) -> plt.Figure:
    """Figure 4: at which token and layer is a step readable, from the question to the answer?"""
    use_style()
    fig, axes = plt.subplots(1, len(maps), figsize=(7.2 * len(maps), 6.5), sharey=True, squeeze=False)
    for ax, table in zip(axes[0], maps):
        image = percent_heatmap(
            ax,
            _grid(table, "layer", "token", "right_way"),
            [],
            _grid(table, "layer", "token", "significant").astype(bool),
        )
        n_layers = table["layer"].nunique()
        ax.set_yticks(range(3, n_layers, 4), [f"L{layer}" for layer in range(3, n_layers, 4)])
        ax.set_xticks(
            range(len(tail_tokens)),
            [cell_text(t, 12) for t in tail_tokens],
            rotation=60,
            ha="right",
            fontsize=8,
        )
        ax.set_title(f"{table['lens'].iloc[0]} lens, step {table['step'].iloc[0]}")
        ax.invert_yaxis()
    axes[0, 0].set_ylabel("Layer (last layer on top)")
    fig.colorbar(image, ax=axes, label="Pairs that move the right way (%)", shrink=0.8)
    fig.suptitle("Where the step becomes readable, from the question mark to the answer")
    return fig


def plot_witness_maps(table: pd.DataFrame) -> plt.Figure:
    """Figure 5: does a new accusation travel down the chain, one witness per few layers?

    Stripes (one row blue, the next one red) are the echo of an accusation, not tracking.
    """
    use_style()
    pairs = list(table["words"].unique())
    fig, axes = plt.subplots(1, len(pairs), figsize=(5.2 * len(pairs), 3.4), sharey=True, squeeze=False)
    for ax, words in zip(axes[0], pairs):
        panel = table[table["words"] == words]
        image = percent_heatmap(
            ax,
            _grid(panel, "hop", "layer", "right_way"),
            panel["hop"].drop_duplicates(),
            _grid(panel, "hop", "layer", "significant").astype(bool),
        )
        layer_axis(ax, panel["layer"].nunique())
        ax.set_title(f'Read as "{words}"')
    axes[0, 0].set_ylabel("Hops from the new accusation")
    fig.colorbar(image, ax=axes, label="Moves toward the\nnew status (%)")
    fig.suptitle(f"{table['lens'].iloc[0]} lens at the end of each witness's own sentence (order: main last)")
    return fig


def plot_quick_vs_free(table: pd.DataFrame, free: pd.DataFrame) -> plt.Figure:
    """Figure 6: the same prompts, answered at once and after writing freely.

    Replies that were cut off are left out on both sides.
    """
    use_style()
    free = free.dropna(subset=["correct"])
    same = table[table["id"].isin(free["id"])]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for frame, label, marker, color in (
        (same, "quick answer", "o", "#6b6b6b"),
        (free, "after writing freely", "s", "#2b5c8f"),
    ):
        accuracy = 100 * frame.groupby("depth")["correct"].mean()
        ax.plot(accuracy.index, accuracy, marker=marker, color=color, linewidth=2, label=label)
    ax.axhline(50, color=PALETTE["chance"], linestyle="--", label="coin flip")
    ax.set_xticks(sorted(free["depth"].unique()))
    ax.set(ylim=(0, 104), xlabel="Depth of the chain", ylabel="Correct (%)")
    ax.set_title(f"Can the model solve the chain at all? ({len(free)} finished replies)")
    legend_below(ax)
    return fig


def plot_lens_quality(quality: pd.DataFrame, full_layers: Sequence[int] | None = None) -> plt.Figure:
    """Check of the lenses: how far is each layer's reading from the final output?"""
    use_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    colors = ("#6b6b6b", "#2b5c8f", "#c2217c", "#d95f02")
    for (lens, rows), color in zip(quality.groupby("lens", sort=False), colors):
        axes[0].plot(rows["layer"], rows["kl"], color=color, linewidth=2, label=lens)
        axes[1].plot(rows["layer"], 100 * rows["p_yes_or_no"], color=color, linewidth=2, label=lens)
    axes[0].set(
        ylabel="Distance to the final output (KL, nats)",
        title="Lower is closer to what the model finally says",
    )
    axes[1].set(
        ylabel="Chance given to any yes/no word (%)", title="When does a lens start to read yes or no?"
    )
    for ax in axes:
        mark_full_attention(ax, full_layers or [])
        layer_axis(ax, quality["layer"].nunique())
        ax.set_ylim(bottom=0)
        legend_below(ax)
    return fig
