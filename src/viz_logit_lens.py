"""Visual, publication-ready plotting suite for Experiment 01 (Logit Lens).

Every plotting function:
  - Uses a clean, colorblind-friendly palette with explicit annotations.
  - Highlights Qwen3.5-4B hybrid full-attention layers vs. Gated DeltaNet layers.
  - Includes bootstrap confidence intervals and chance baselines where relevant.
  - Optionally saves high-DPI PNGs directly to ``results/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns

from .logit_lens import FullSequenceLogitLens, bootstrap_ci, compute_macro_f1
from .part_data import ParsedPuzzle, depth_bin_order, puzzle_to_networkx

# Consistent colorblind-friendly palette across all figures
PALETTE = {
    "yes": "#1b9e77",        # Teal green (IN / believed)
    "no": "#d95f02",         # Burnt orange (OUT / disbelieved)
    "full_attn": "#e7298a",  # Magenta highlight for full-attention layers
    "linear_attn": "#377eb8",# Steel blue for Gated DeltaNet linear layers
    "chain": "#2b5c8f",      # Deep blue
    "star_tree": "#7b3294",  # Purple
    "correct": "#1b9e77",    # Teal green
    "wrong": "#d95f02",      # Burnt orange
    "neutral": "#666666",    # Slate gray
    "chance": "#999999",
}


def set_publication_style() -> None:
    """Configure clean matplotlib/seaborn defaults for readability in Colab & papers."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 200,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "grid.alpha": 0.3,
        }
    )


def _save_if_requested(fig: plt.Figure, save_path: Optional[str | Path]) -> None:
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight", dpi=200)


def _add_full_attn_markers(
    ax: plt.Axes,
    full_attn_layers: Iterable[int],
    label_once: bool = True,
) -> None:
    """Draw subtle vertical magenta lines at Qwen3.5 full-attention layers."""
    full_attn_layers = list(full_attn_layers)
    for idx, layer in enumerate(full_attn_layers):
        ax.axvline(
            layer,
            color=PALETTE["full_attn"],
            linestyle="--",
            linewidth=0.9,
            alpha=0.35,
            label="Full-Attention layer" if (label_once and idx == 0) else None,
        )


def _draw_attack_graph(ax: plt.Axes, puzzle: ParsedPuzzle, title: str) -> None:
    """Render a compact, readable attack-graph diagram colored by IN/OUT status."""
    g = puzzle_to_networkx(puzzle, relevant_only=True)
    # Hierarchical layout by distance from main witness (left=leaf, right=main witness)
    max_d = max(puzzle.node_dist_to_root.values()) if puzzle.node_dist_to_root else 0
    layers_by_x: dict[int, list[str]] = {}
    for node in g.nodes():
        x = max_d - puzzle.node_dist_to_root.get(node, 0)
        layers_by_x.setdefault(x, []).append(node)

    pos: dict[str, tuple[float, float]] = {}
    for x, members in layers_by_x.items():
        members_sorted = sorted(members)
        n = len(members_sorted)
        for i, node in enumerate(members_sorted):
            y = (i - (n - 1) / 2.0) * 1.15
            pos[node] = (float(x), float(y))

    colors = [
        PALETTE["yes"] if g.nodes[n]["status"] == "IN" else PALETTE["no"]
        for n in g.nodes()
    ]
    edgecolors = [
        "#111111" if g.nodes[n]["is_main"] else "#ffffff" for n in g.nodes()
    ]
    linewidths = [2.6 if g.nodes[n]["is_main"] else 1.0 for n in g.nodes()]

    nx.draw_networkx_edges(
        g,
        pos,
        ax=ax,
        arrows=True,
        arrowstyle="-|>",
        arrowsize=13,
        width=1.4,
        edge_color="#555555",
        connectionstyle="arc3,rad=0.04",
    )
    nx.draw_networkx_nodes(
        g,
        pos,
        ax=ax,
        node_color=colors,
        edgecolors=edgecolors,
        linewidths=linewidths,
        node_size=520,
    )
    short_labels = {
        n: (f"* {n[:7]}" if g.nodes[n]["is_main"] else n[:7]) for n in g.nodes()
    }
    nx.draw_networkx_labels(
        g, pos, labels=short_labels, ax=ax, font_size=7.5, font_color="white", font_weight="bold"
    )
    ax.set_title(title, fontsize=10.5)
    ax.axis("off")


def plot_dataset_overview(
    puzzles: list[ParsedPuzzle],
    df: pd.DataFrame,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 1: Stratified sample composition + visual examples of a chain and star-tree puzzle."""
    set_publication_style()
    fig = plt.figure(figsize=(15, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.0], hspace=0.35, wspace=0.25)

    # Panel A: Depth distribution by shape
    ax1 = fig.add_subplot(gs[0, 0])
    for shape, color, label in [
        ("chain", PALETTE["chain"], "Linear Chain"),
        ("star_tree", PALETTE["star_tree"], "Star Tree"),
    ]:
        sub = df[df["shape"] == shape]
        if len(sub):
            ax1.hist(
                sub["depth"],
                bins=range(0, int(df["depth"].max()) + 3, 2),
                alpha=0.65,
                color=color,
                edgecolor="white",
                label=f"{label} (n={len(sub)})",
            )
    ax1.set_title("A. Sampled Graph Depth Distribution by Shape")
    ax1.set_xlabel("Main-Component Attack Depth (edges from deepest leaf to root)")
    ax1.set_ylabel("Number of Puzzles")
    ax1.legend()

    # Panel B: Class & condition balance
    ax2 = fig.add_subplot(gs[0, 1])
    cond_rows = []
    for shape in ("chain", "star_tree"):
        sub = df[df["shape"] == shape]
        if len(sub) == 0:
            continue
        cond_rows.append(
            {
                "Group": f"{shape}\n(n={len(sub)})",
                "Yes (%)": 100.0 * (sub["binary_label"] == "yes").mean(),
                "Ordered (%)": 100.0 * sub["is_ordered"].mean(),
                "Has Irrelevant (%)": 100.0 * sub["has_irrelevant"].mean(),
            }
        )
    cond_df = pd.DataFrame(cond_rows).set_index("Group")
    cond_df.plot(
        kind="bar",
        ax=ax2,
        color=[PALETTE["yes"], PALETTE["linear_attn"], PALETTE["no"]],
        edgecolor="white",
        rot=0,
    )
    ax2.set_ylim(0, 105)
    ax2.axhline(50, color=PALETTE["chance"], linestyle=":", linewidth=1.0)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("B. Label & Structural Factor Balance")
    ax2.legend(loc="upper right", frameon=True)

    # Panel C: Real shallow chain puzzle diagram
    ax3 = fig.add_subplot(gs[1, 0])
    chains = sorted([p for p in puzzles if p.shape == "chain"], key=lambda p: p.depth)
    if chains:
        ex_chain = chains[0]
        _draw_attack_graph(
            ax3,
            ex_chain,
            f"C. Example Chain ({ex_chain.id}, depth={ex_chain.depth}, answer={ex_chain.binary_label.upper()})",
        )
    else:
        ax3.axis("off")

    # Panel D: Real shallow star-tree puzzle diagram
    ax4 = fig.add_subplot(gs[1, 1])
    stars = sorted([p for p in puzzles if p.shape == "star_tree"], key=lambda p: (p.n_relevant, p.depth))
    if stars:
        ex_star = stars[0]
        _draw_attack_graph(
            ax4,
            ex_star,
            f"D. Example Star Tree ({ex_star.id}, depth={ex_star.depth}, answer={ex_star.binary_label.upper()})",
        )
    else:
        ax4.axis("off")

    in_patch = mpatches.Patch(color=PALETTE["yes"], label="IN (Believed)")
    out_patch = mpatches.Patch(color=PALETTE["no"], label="OUT (Disbelieved)")
    main_patch = mpatches.Patch(facecolor="white", edgecolor="#111111", linewidth=2, label="* Main Witness (Root)")
    fig.legend(
        handles=[in_patch, out_patch, main_patch],
        loc="lower center",
        ncol=3,
        frameon=True,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.suptitle(
        f"PART Dataset Overview — Stratified Sample (N = {len(df)} puzzles from train.jsonl)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_behavioral_baseline(
    summary_df: pd.DataFrame,
    model_id: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 2: Final-layer (No-CoT) accuracy vs. depth, Steging parity bias, and factors."""
    set_publication_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel A: Accuracy vs Depth Bin by Shape (with 95% bootstrap CIs)
    ax = axes[0]
    bins_present = [b for b in depth_bin_order() if b in set(summary_df["depth_bin"])]
    x_pos = np.arange(len(bins_present))
    for shape, color, marker, label in [
        ("chain", PALETTE["chain"], "o", "Linear Chain"),
        ("star_tree", PALETTE["star_tree"], "s", "Star Tree"),
    ]:
        sub = summary_df[summary_df["shape"] == shape]
        means, los, his, xs = [], [], [], []
        for idx, b in enumerate(bins_present):
            vals = sub[sub["depth_bin"] == b]["final_correct"].to_numpy()
            if len(vals) >= 2:
                m, lo, hi = bootstrap_ci(vals, n_boot=500)
                xs.append(idx)
                means.append(100 * m)
                los.append(100 * (m - lo))
                his.append(100 * (hi - m))
        if xs:
            ax.errorbar(
                xs,
                means,
                yerr=[los, his],
                fmt=f"-{marker}",
                color=color,
                capsize=4,
                linewidth=2.0,
                label=label,
            )
    ax.axhline(50, color=PALETTE["chance"], linestyle="--", linewidth=1.1, label="50% Chance")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(bins_present, rotation=25)
    ax.set_ylim(-2, 105)
    ax.set_xlabel("Graph Depth Bin")
    ax.set_ylabel("Direct-Answer Accuracy (%)")
    ax.set_title("A. Accuracy vs. Graph Depth (±95% CI)")
    ax.legend(loc="best")

    # Panel B: Steging et al. (2025) Chain Parity / Yes-Bias Test
    ax = axes[1]
    chains = summary_df[summary_df["shape"] == "chain"]
    if len(chains):
        parity_groups = [
            ("odd_nodes_yes", "Even Depth\n(Odd nodes → YES)", PALETTE["yes"]),
            ("even_nodes_no", "Odd Depth\n(Even nodes → NO)", PALETTE["no"]),
        ]
        labels, accs, errs_lo, errs_hi, colors, p_yes_rates = [], [], [], [], [], []
        for key, lbl, col in parity_groups:
            sub = chains[chains["chain_node_parity"] == key]
            if len(sub):
                m, lo, hi = bootstrap_ci(sub["final_correct"].to_numpy(), n_boot=500)
                labels.append(f"{lbl}\n(n={len(sub)})")
                accs.append(100 * m)
                errs_lo.append(100 * (m - lo))
                errs_hi.append(100 * (hi - m))
                colors.append(col)
                p_yes_rates.append(100 * sub["final_pred_int"].mean())
        bars = ax.bar(
            range(len(labels)),
            accs,
            yerr=[errs_lo, errs_hi],
            color=colors,
            capsize=5,
            width=0.55,
            edgecolor="white",
        )
        for bar, acc, pyr in zip(bars, accs, p_yes_rates):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(acc + 6, 96),
                f"{acc:.1f}%\n(Pred YES: {pyr:.0f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels)
    ax.axhline(50, color=PALETTE["chance"], linestyle="--", linewidth=1.1)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("B. Chain Parity & Acceptance Bias Test")

    # Panel C: Ordered vs. Shuffled & Clean vs. With Irrelevant
    ax = axes[2]
    factor_specs = [
        ("Ordered", summary_df[summary_df["is_ordered"]]),
        ("Shuffled", summary_df[~summary_df["is_ordered"]]),
        ("No Irrel.", summary_df[~summary_df["has_irrelevant"]]),
        ("With Irrel.", summary_df[summary_df["has_irrelevant"]]),
    ]
    f_labels, f_means, f_lo, f_hi = [], [], [], []
    f_colors = [PALETTE["linear_attn"], "#7aa6d6", PALETTE["yes"], "#e69f66"]
    for lbl, sub in factor_specs:
        if len(sub):
            m, lo, hi = bootstrap_ci(sub["final_correct"].to_numpy(), n_boot=500)
            f_labels.append(f"{lbl}\n(n={len(sub)})")
            f_means.append(100 * m)
            f_lo.append(100 * (m - lo))
            f_hi.append(100 * (hi - m))
    bars = ax.bar(
        range(len(f_labels)),
        f_means,
        yerr=[f_lo, f_hi],
        color=f_colors[: len(f_labels)],
        capsize=4,
        edgecolor="white",
    )
    for bar, val in zip(bars, f_means):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            min(val + 3, 98),
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.axhline(50, color=PALETTE["chance"], linestyle="--", linewidth=1.1)
    ax.set_xticks(range(len(f_labels)))
    ax.set_xticklabels(f_labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("C. Ordering & Irrelevant Testimony Effects")

    overall_acc = 100 * summary_df["final_correct"].mean()
    overall_f1 = 100 * compute_macro_f1(summary_df["label_int"], summary_df["final_pred_int"])
    yes_rate = 100 * summary_df["final_pred_int"].mean()
    fig.suptitle(
        f"No-CoT Behavioral Baseline ({model_id}) — Acc: {overall_acc:.1f}% | Macro-F1: {overall_f1:.1f}% | Pred-YES Rate: {yes_rate:.1f}%",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_logit_lens_trajectories(
    per_layer_df: pd.DataFrame,
    full_attn_layers: list[int],
    model_id: str,
    seed: int = 42,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 3: Core Logit Lens trajectories across all layers with hybrid markers."""
    set_publication_style()
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    layers = sorted(dec["layer"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2))

    # Panel A: Mean logit("yes") - logit("no") by Ground Truth & Correctness
    ax = axes[0]
    _add_full_attn_markers(ax, full_attn_layers)
    groups = [
        ("yes", 1, PALETTE["yes"], "-", "True YES (Final Correct)"),
        ("yes", 0, PALETTE["yes"], ":", "True YES (Final Wrong)"),
        ("no", 1, PALETTE["no"], "-", "True NO (Final Correct)"),
        ("no", 0, PALETTE["no"], ":", "True NO (Final Wrong)"),
    ]
    final_correct_map = (
        dec[dec["layer"] == max(layers)].set_index("id")["correct"].to_dict()
    )
    dec["final_correct"] = dec["id"].map(final_correct_map)

    for lbl, fc, color, ls, title in groups:
        sub = dec[(dec["binary_label"] == lbl) & (dec["final_correct"] == fc)]
        if sub["id"].nunique() < 2:
            continue
        stats_l = sub.groupby("layer")["logit_diff"].agg(["mean", "sem"]).reindex(layers)
        ax.plot(
            layers,
            stats_l["mean"],
            color=color,
            linestyle=ls,
            linewidth=2.2 if ls == "-" else 1.7,
            label=f"{title} (n={sub['id'].nunique()})",
        )
        ax.fill_between(
            layers,
            stats_l["mean"] - 1.96 * stats_l["sem"],
            stats_l["mean"] + 1.96 * stats_l["sem"],
            color=color,
            alpha=0.14 if ls == "-" else 0.08,
        )
    ax.axhline(0, color="#222222", linewidth=1.0, linestyle="-")
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel('Logit Diff: logit("yes") − logit("no")')
    ax.set_title("A. Answer Logit Trajectory (±95% SEM)")
    ax.legend(loc="best", fontsize=8.3)

    # Panel B: Layer-by-layer Accuracy & Macro-F1 vs Shuffled-Label Control
    ax = axes[1]
    _add_full_attn_markers(ax, full_attn_layers, label_once=False)
    rng = np.random.default_rng(seed)
    accs, f1s, ctrl_accs = [], [], []
    id_labels = dec.drop_duplicates("id").set_index("id")["binary_label"]
    shuffled_map = dict(zip(id_labels.index, rng.permutation(id_labels.values)))

    for l in layers:
        sub = dec[dec["layer"] == l]
        y_true = (sub["binary_label"] == "yes").astype(int).to_numpy()
        y_pred = (sub["pred_binary"] == "yes").astype(int).to_numpy()
        accs.append(100.0 * np.mean(y_true == y_pred))
        f1s.append(100.0 * compute_macro_f1(y_true, y_pred))
        y_shuf = np.array([1 if shuffled_map[i] == "yes" else 0 for i in sub["id"]])
        ctrl_accs.append(100.0 * np.mean(y_shuf == y_pred))

    ax.plot(layers, accs, color=PALETTE["chain"], linewidth=2.3, label="Accuracy (%)")
    ax.plot(layers, f1s, color=PALETTE["star_tree"], linewidth=2.0, linestyle="-.", label="Macro-F1 (%)")
    ax.plot(layers, ctrl_accs, color=PALETTE["chance"], linewidth=1.5, linestyle=":", label="Shuffled-label control")
    ax.axhline(50, color="#cccccc", linewidth=1.0)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel("Score (%)")
    ax.set_title("B. Layer-wise Accuracy & Macro-F1")
    ax.legend(loc="best")

    # Panel C: Answer Subspace Alignment — P(yes)+P(no) & KL(p_final || p_layer)
    ax = axes[2]
    _add_full_attn_markers(ax, full_attn_layers, label_once=False)
    mass_mean = dec.groupby("layer")["p_answer_mass"].mean().reindex(layers)
    kl_mean = dec.groupby("layer")["kl_to_final"].mean().reindex(layers)

    l1 = ax.plot(
        layers,
        100.0 * mass_mean,
        color=PALETTE["yes"],
        linewidth=2.3,
        label="P(yes) + P(no) mass (%)",
    )
    ax.set_xlabel("Decoder Layer")
    ax.set_ylabel("Answer Token Probability Mass (%)", color=PALETTE["yes"])
    ax.tick_params(axis="y", labelcolor=PALETTE["yes"])
    ax.set_ylim(0, 105)

    ax_twin = ax.twinx()
    l2 = ax_twin.plot(
        layers,
        kl_mean,
        color=PALETTE["no"],
        linewidth=2.0,
        linestyle="--",
        label="KL(final || layer) [nats]",
    )
    ax_twin.set_ylabel("KL Divergence to Final Layer (nats)", color=PALETTE["no"])
    ax_twin.tick_params(axis="y", labelcolor=PALETTE["no"])
    ax_twin.spines["top"].set_visible(False)

    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="center left")
    ax.set_title("C. Answer Subspace Convergence")

    fig.suptitle(
        f"Logit Lens Layer-by-Layer Trajectories ({model_id}) — Dashed Magenta = Full-Attention Layers",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_depth_vs_layer_heatmap(
    per_layer_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    full_attn_layers: list[int],
    model_id: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 4: Core Hypothesis Test — Depth x Layer accuracy/margin heatmaps + emergence correlation."""
    set_publication_style()
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    bins_present = [b for b in depth_bin_order() if b in set(dec["depth_bin"])]
    layers = sorted(dec["layer"].unique())
    full_set = set(full_attn_layers)
    x_labels = [f"{l}*" if l in full_set else str(l) for l in layers]

    fig = plt.figure(figsize=(17.5, 5.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1.25, 1.0], wspace=0.28)

    # Panel A: Heatmap of Layer Accuracy by Depth Bin
    ax1 = fig.add_subplot(gs[0, 0])
    piv_acc = (
        dec.pivot_table(index="depth_bin", columns="layer", values="correct", aggfunc="mean")
        .reindex(index=bins_present, columns=layers)
        * 100.0
    )
    sns.heatmap(
        piv_acc,
        ax=ax1,
        cmap="RdYlGn",
        vmin=0,
        vmax=100,
        xticklabels=x_labels,
        yticklabels=True,
        cbar_kws={"label": "Accuracy (%)"},
    )
    ax1.tick_params(axis="x", labelrotation=90, labelsize=7.5)
    ax1.set_xlabel("Decoder Layer (* = Full Attention)")
    ax1.set_ylabel("Graph Depth Bin")
    ax1.set_title("A. Accuracy Heatmap: Depth × Layer")

    # Panel B: Heatmap of Signed Logit Margin by Depth Bin
    ax2 = fig.add_subplot(gs[0, 1])
    piv_margin = (
        dec.pivot_table(index="depth_bin", columns="layer", values="signed_margin", aggfunc="mean")
        .reindex(index=bins_present, columns=layers)
    )
    vmax = float(np.nanpercentile(np.abs(piv_margin.to_numpy()), 95)) if piv_margin.size else 1.0
    vmax = max(vmax, 1.0)
    sns.heatmap(
        piv_margin,
        ax=ax2,
        cmap="RdBu",
        center=0.0,
        vmin=-vmax,
        vmax=vmax,
        xticklabels=x_labels,
        yticklabels=True,
        cbar_kws={"label": "Signed Margin (+ = toward truth)"},
    )
    ax2.tick_params(axis="x", labelrotation=90, labelsize=7.5)
    ax2.set_xlabel("Decoder Layer (* = Full Attention)")
    ax2.set_ylabel("")
    ax2.set_title("B. Signed Logit Margin: Depth × Layer")

    # Panel C: Emergence Layer vs. Exact Graph Depth Scatter + Trend
    ax3 = fig.add_subplot(gs[0, 2])
    for shape, color, marker, label in [
        ("chain", PALETTE["chain"], "o", "Chain (correct)"),
        ("star_tree", PALETTE["star_tree"], "s", "Star Tree (correct)"),
    ]:
        sub = summary_df[
            (summary_df["shape"] == shape) & (summary_df["final_correct"] == 1)
        ].dropna(subset=["truth_emergence_layer"])
        if len(sub):
            ax3.scatter(
                sub["depth"],
                sub["truth_emergence_layer"],
                c=color,
                marker=marker,
                alpha=0.55,
                s=28,
                label=f"{label} (n={len(sub)})",
            )

    correct_all = summary_df[summary_df["final_correct"] == 1].dropna(
        subset=["truth_emergence_layer"]
    )
    if (
        len(correct_all) >= 5
        and correct_all["depth"].nunique() >= 2
        and correct_all["truth_emergence_layer"].nunique() >= 2
    ):
        from scipy import stats as sp_stats

        rho, pval = sp_stats.spearmanr(
            correct_all["depth"], correct_all["truth_emergence_layer"]
        )
        # Binned median trend line
        trend = correct_all.groupby("depth_bin").agg(
            med_depth=("depth", "median"),
            med_layer=("truth_emergence_layer", "median"),
        ).sort_values("med_depth")
        ax3.plot(
            trend["med_depth"],
            trend["med_layer"],
            color="#111111",
            linewidth=2.2,
            marker="D",
            markersize=5,
            label=f"Bin median (ρ={rho:+.2f}, p={pval:.3g})",
        )
    for l in full_attn_layers:
        ax3.axhline(l, color=PALETTE["full_attn"], linestyle="--", linewidth=0.7, alpha=0.25)
    ax3.set_xlabel("Exact Graph Depth")
    ax3.set_ylabel("Truth Emergence Layer (0..31)")
    ax3.set_title("C. Emergence Layer vs. Graph Depth")
    ax3.legend(loc="best", fontsize=8.3)

    fig.suptitle(
        f"Hypothesis Test: Does Answer Emergence Shift Deeper with Graph Depth? ({model_id})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_hybrid_layer_contributions(
    per_layer_df: pd.DataFrame,
    full_attn_layers: list[int],
    hybrid_stats: dict,
    model_id: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 5: Qwen3.5 Hybrid Diagnostic — Gated DeltaNet vs. Full-Attention layer updates."""
    set_publication_style()
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    dec["abs_delta_ld"] = dec["delta_logit_diff"].abs()
    layers = sorted(dec["layer"].unique())
    full_set = set(full_attn_layers)

    layer_agg = dec.groupby("layer", as_index=False).agg(
        mean_abs_delta=("abs_delta_ld", "mean"),
        sem_abs_delta=("abs_delta_ld", "sem"),
        mean_signed_gain=("delta_signed_margin", "mean"),
        sem_signed_gain=("delta_signed_margin", "sem"),
    ).sort_values("layer")
    bar_colors = [
        PALETTE["full_attn"] if int(l) in full_set else PALETTE["linear_attn"]
        for l in layer_agg["layer"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2))

    # Panel A: Per-layer |Δ logit_diff| magnitude
    ax = axes[0]
    ax.bar(
        layer_agg["layer"],
        layer_agg["mean_abs_delta"],
        yerr=1.96 * layer_agg["sem_abs_delta"].fillna(0),
        color=bar_colors,
        capsize=2,
        edgecolor="white",
    )
    ax.set_xticks(layers)
    ax.set_xticklabels([str(l) for l in layers], fontsize=8)
    ax.set_xlabel("Decoder Layer Index")
    ax.set_ylabel("Mean |Δ logit_diff| per Layer")
    p_abs = hybrid_stats.get("mannwhitney_abs_delta_p", float("nan"))
    ax.set_title(
        f"A. Magnitude of Logit-Diff Update per Layer (Full vs. Linear MWU p={p_abs:.3g})"
    )

    # Panel B: Per-layer signed correctness gain Δ(signed_margin)
    ax = axes[1]
    ax.bar(
        layer_agg["layer"],
        layer_agg["mean_signed_gain"],
        yerr=1.96 * layer_agg["sem_signed_gain"].fillna(0),
        color=bar_colors,
        capsize=2,
        edgecolor="white",
    )
    ax.axhline(0, color="#222222", linewidth=1.0)
    ax.set_xticks(layers)
    ax.set_xticklabels([str(l) for l in layers], fontsize=8)
    ax.set_xlabel("Decoder Layer Index")
    ax.set_ylabel("Mean Δ Signed Margin (+ = pushes toward truth)")
    p_sg = hybrid_stats.get("mannwhitney_signed_gain_p", float("nan"))
    ax.set_title(
        f"B. Signed Correctness Gain per Layer (Full vs. Linear MWU p={p_sg:.3g})"
    )

    full_patch = mpatches.Patch(
        color=PALETTE["full_attn"],
        label=f"Full Attention ({len(full_set)} layers) — mean |Δ|={hybrid_stats.get('full_mean_abs_delta', float('nan')):.2f}",
    )
    lin_patch = mpatches.Patch(
        color=PALETTE["linear_attn"],
        label=f"Gated DeltaNet Linear ({len(layers) - len(full_set)} layers) — mean |Δ|={hybrid_stats.get('linear_mean_abs_delta', float('nan')):.2f}",
    )
    fig.legend(
        handles=[full_patch, lin_patch],
        loc="upper center",
        ncol=2,
        frameon=True,
        bbox_to_anchor=(0.5, 0.99),
    )
    fig.suptitle(
        f"Hybrid Architecture Attribution: Which Layers Drive the Decision? ({model_id})",
        fontsize=13,
        fontweight="bold",
        y=1.06,
    )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_failure_autopsy(
    per_layer_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    full_attn_layers: list[int],
    model_id: str,
    max_spaghetti: int = 25,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 6: Quadrant spaghetti trajectories (TP/TN/FP/FN) + sign-flip distribution."""
    set_publication_style()
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    quad_map = summary_df.set_index("id")["outcome_quadrant"].to_dict()
    dec["outcome_quadrant"] = dec["id"].map(quad_map)
    layers = sorted(dec["layer"].unique())

    fig = plt.figure(figsize=(16.5, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.1, 1.1, 0.95], hspace=0.35, wspace=0.28)

    quads = [
        ("TP (True YES -> Pred YES)", (0, 0), PALETTE["yes"]),
        ("TN (True NO -> Pred NO)", (0, 1), PALETTE["chain"]),
        ("FP (True NO -> Pred YES)", (1, 0), PALETTE["no"]),
        ("FN (True YES -> Pred NO)", (1, 1), PALETTE["star_tree"]),
    ]

    y_lim_val = max(
        float(np.nanpercentile(np.abs(dec["logit_diff"].to_numpy()), 98)) if len(dec) else 5.0,
        2.0,
    )
    for title, (r, c), color in quads:
        ax = fig.add_subplot(gs[r, c])
        _add_full_attn_markers(ax, full_attn_layers, label_once=False)
        sub = dec[dec["outcome_quadrant"] == title]
        ids = list(sub["id"].unique())
        if ids:
            for pid in ids[:max_spaghetti]:
                p_sub = sub[sub["id"] == pid].sort_values("layer")
                ax.plot(p_sub["layer"], p_sub["logit_diff"], color=color, alpha=0.22, linewidth=1.0)
            mean_curve = sub.groupby("layer")["logit_diff"].mean().reindex(layers)
            ax.plot(layers, mean_curve, color="#111111", linewidth=2.4, label="Quadrant mean")
        ax.axhline(0, color="#333333", linewidth=1.0, linestyle="--")
        ax.set_ylim(-y_lim_val * 1.1, y_lim_val * 1.1)
        ax.set_title(f"{title} (n={len(ids)})", fontsize=10.5)
        ax.set_xlabel("Decoder Layer")
        ax.set_ylabel('logit("yes") − logit("no")')

    # Right column top: Sign-flip histogram (correct vs incorrect)
    ax_flips = fig.add_subplot(gs[0, 2])
    max_flip = int(summary_df["n_flips"].max()) if len(summary_df) else 5
    bins = np.arange(-0.5, max(max_flip, 4) + 1.5, 1.0)
    for fc, col, lbl in [
        (1, PALETTE["correct"], "Correct"),
        (0, PALETTE["wrong"], "Wrong"),
    ]:
        sub = summary_df[summary_df["final_correct"] == fc]
        if len(sub):
            ax_flips.hist(
                sub["n_flips"],
                bins=bins,
                alpha=0.65,
                color=col,
                edgecolor="white",
                label=f"{lbl} (mean={sub['n_flips'].mean():.1f})",
            )
    ax_flips.set_xlabel("Sign Flips Across Layers 0..31")
    ax_flips.set_ylabel("Number of Puzzles")
    ax_flips.set_title("Parity-Flip Activity Across Layers")
    ax_flips.legend()

    # Right column bottom: "Lost Correct Answer" diagnostic (peak layer vs final layer)
    ax_lost = fig.add_subplot(gs[1, 2])
    wrong_df = summary_df[summary_df["final_correct"] == 0]
    if len(wrong_df):
        ax_lost.scatter(
            wrong_df["peak_correct_layer"],
            wrong_df["peak_signed_margin"],
            c=np.where(wrong_df["lost_correct_answer"], PALETTE["full_attn"], PALETTE["neutral"]),
            alpha=0.75,
            s=36,
        )
        ax_lost.axhline(0.5, color=PALETTE["full_attn"], linestyle="--", linewidth=1.0)
        n_lost = int(wrong_df["lost_correct_answer"].sum())
        ax_lost.set_title(
            f"Errors That Knew Answer Earlier: {n_lost}/{len(wrong_df)}"
        )
    else:
        ax_lost.set_title("Errors That Knew Answer Earlier: 0/0")
    ax_lost.set_xlabel("Layer with Peak Correct Margin")
    ax_lost.set_ylabel("Peak Signed Margin (on Error Puzzles)")

    fig.suptitle(
        f"Failure Mode & Bias Autopsy ({model_id}) — Individual & Mean Logit Trajectories",
        fontsize=13.5,
        fontweight="bold",
        y=0.98,
    )
    _save_if_requested(fig, save_path)
    return fig


def plot_condition_breakdowns(
    per_layer_df: pd.DataFrame,
    full_attn_layers: list[int],
    model_id: str,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 7: Layer accuracy & signed-margin curves across structural conditions."""
    set_publication_style()
    dec = per_layer_df[per_layer_df["layer"] >= 0].copy()
    layers = sorted(dec["layer"].unique())

    fig, axes = plt.subplots(1, 3, figsize=(17.0, 4.9))
    panels = [
        (
            axes[0],
            "shape",
            [("chain", PALETTE["chain"], "Linear Chain"), ("star_tree", PALETTE["star_tree"], "Star Tree")],
            "A. Graph Shape: Chain vs. Star Tree",
        ),
        (
            axes[1],
            "is_ordered",
            [(True, PALETTE["linear_attn"], "Ordered (root-first)"), (False, PALETTE["no"], "Shuffled Order")],
            "B. Testimony Order: Ordered vs. Shuffled",
        ),
        (
            axes[2],
            "has_irrelevant",
            [(False, PALETTE["yes"], "No Irrelevant Testimony"), (True, PALETTE["no"], "With Irrelevant Testimony")],
            "C. Distractor Noise: Clean vs. Irrelevant",
        ),
    ]

    for ax, col, specs, title in panels:
        _add_full_attn_markers(ax, full_attn_layers, label_once=False)
        for val, color, lbl in specs:
            sub = dec[dec[col] == val]
            if len(sub) == 0:
                continue
            acc_l = sub.groupby("layer")["correct"].mean().reindex(layers) * 100.0
            n_puz = sub["id"].nunique()
            ax.plot(layers, acc_l, color=color, linewidth=2.2, label=f"{lbl} (n={n_puz})")
        ax.axhline(50, color=PALETTE["chance"], linestyle=":", linewidth=1.0)
        ax.set_ylim(0, 105)
        ax.set_xlabel("Decoder Layer")
        ax.set_ylabel("Layer Accuracy (%)")
        ax.set_title(title)
        ax.legend(loc="best")

    fig.suptitle(
        f"Structural Condition Breakdowns Across Layers ({model_id})",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig


def plot_token_by_layer_grid(
    result: FullSequenceLogitLens,
    full_attn_layers: list[int],
    layer_stride: int = 2,
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Fig 8: Classic 2D Logit Lens Grid (Layers × Tokens) with top-1 token text overlays."""
    set_publication_style()
    n_total_rows = len(result.layer_labels)
    # Always include emb (0), full-attention layers, strided layers, and final layer
    keep_rows = sorted(
        set([0, n_total_rows - 1])
        | set(range(1, n_total_rows, layer_stride))
        | {l + 1 for l in full_attn_layers if (l + 1) < n_total_rows}
    )

    ld_mat = result.logit_diff[keep_rows, :]
    tok_grid = [result.top1_tokens[i] for i in keep_rows]
    full_set = set(full_attn_layers)
    y_labels = []
    for i in keep_rows:
        lbl = result.layer_labels[i]
        if i > 0 and (i - 1) in full_set:
            lbl = f"{lbl} *"
        y_labels.append(lbl)

    n_rows, n_cols = ld_mat.shape
    fig_w = max(12.0, n_cols * 0.72)
    fig_h = max(6.5, n_rows * 0.42)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    vmax = max(float(np.nanpercentile(np.abs(ld_mat), 97)), 2.0)
    cmap = plt.get_cmap("RdYlGn")
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    im = ax.imshow(ld_mat, aspect="auto", cmap=cmap, norm=norm)
    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label('logit("yes") − logit("no")   [Red = NO, Green = YES]')

    for r in range(n_rows):
        for c in range(n_cols):
            val = ld_mat[r, c]
            txt = tok_grid[r][c].strip() or "_"
            if len(txt) > 7:
                txt = txt[:6] + "…"
            # Choose readable text contrast based on background intensity
            text_color = "white" if abs(val) > 0.62 * vmax else "#111111"
            ax.text(
                c,
                r,
                txt,
                ha="center",
                va="center",
                fontsize=7.3,
                color=text_color,
                fontweight="bold" if c == n_cols - 1 else "normal",
            )

    # Highlight the final answer column with a bold frame
    rect = mpatches.Rectangle(
        (n_cols - 1.5, -0.5),
        1.0,
        n_rows,
        fill=False,
        edgecolor="#111111",
        linewidth=2.2,
    )
    ax.add_patch(rect)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(result.input_tokens, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(y_labels, fontsize=8.5)
    ax.set_xlabel("Prompt Tokens (last window ending at answer position, boxed)")
    ax.set_ylabel("Layer (* = Full Attention)")

    p = result.puzzle
    verdict = "CORRECT" if result.final_correct else "WRONG"
    ax.set_title(
        f"2D Logit Lens: {p.id} | {p.shape} (depth={p.depth}, ordered={p.is_ordered}) | "
        f"True={p.binary_label.upper()}, Pred={result.final_pred.upper()} ({verdict})",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    fig.tight_layout()
    _save_if_requested(fig, save_path)
    return fig
