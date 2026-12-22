"""Colours, style and small helpers shared by all figures."""

from __future__ import annotations

import unicodedata
from collections.abc import Iterable
from functools import cache, lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

# Dark2 / Set1 colours that stay apart for colour-blind readers.
PALETTE = {
    "yes": "#1b9e77",
    "no": "#d95f02",
    "full_attention": "#c2217c",
    "linear_attention": "#377eb8",
    "chain": "#2b5c8f",
    "star_tree": "#7b3294",
    "own answer": "#333333",
    "correct answer": "#d95f02",
    "chance": "#8c8c8c",
}


@lru_cache(maxsize=1)
def _cjk_font() -> str | None:
    """Name of an installed font with Chinese characters, if there is one.

    Middle layers often read Chinese words, so hiding them would hide a result.
    """
    files = {Path(path).name: path for path in font_manager.findSystemFonts()}
    for file_name in ("NotoSansCJK-Regular.ttc", "NotoSansSC-Regular.otf", "wqy-zenhei.ttc"):
        if file_name in files:
            font_manager.fontManager.addfont(files[file_name])
            return font_manager.FontProperties(fname=files[file_name]).get_name()
    installed = {font.name for font in font_manager.fontManager.ttflist}
    windows_and_mac = ("Microsoft YaHei", "SimHei", "PingFang SC", "Arial Unicode MS")
    return next((name for name in windows_and_mac if name in installed), None)


def use_style() -> None:
    """Set the look of all figures."""
    plt.rcParams.update(plt.rcParamsDefault)
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "font.family": ["DejaVu Sans"] + ([_cjk_font()] if _cjk_font() else []),
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titlelocation": "left",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.fontsize": 9,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )


@cache
def _can_draw(character: str) -> bool:
    """Is this character in one of the fonts that the figures use?"""
    names = ["DejaVu Sans"] + ([_cjk_font()] if _cjk_font() else [])
    fonts = [font_manager.get_font(font_manager.findfont(name)) for name in names]
    return any(font.get_char_index(ord(character)) for font in fonts)


def cell_text(token: str, max_len: int = 8) -> str:
    """Make a token fit into a small cell and stay readable.

    Spaces and line breaks become visible, long words are cut, and characters that the
    fonts cannot draw are replaced by the name of their script, e.g. "[Arabic]".
    """
    text = token.replace("\n", "⏎").strip() or "␣"
    for character in text:
        if not _can_draw(character):
            return f"[{unicodedata.name(character, 'UNKNOWN').split()[0].capitalize()}]"
    # A dollar sign would switch matplotlib to formula mode.
    return (text if len(text) <= max_len else text[: max_len - 1] + "…").replace("$", r"\$")


def mark_full_attention(ax: plt.Axes, layers: Iterable[int], label: bool = False) -> None:
    """Thin dashed lines at the full-attention layers."""
    for number, layer in enumerate(layers):
        ax.axvline(
            layer,
            color=PALETTE["full_attention"],
            linestyle="--",
            linewidth=0.8,
            alpha=0.45,
            zorder=0,
            label="full-attention layer" if label and number == 0 else None,
        )


def layer_axis(ax: plt.Axes, n_layers: int, every: int = 4) -> None:
    """Label the layers 3, 7, 11, ... (the full-attention layers of Qwen3.5-4B)."""
    ax.set_xticks(range(every - 1, n_layers, every))
    ax.set_xlim(-0.5, n_layers - 0.5)
    ax.set_xlabel("Layer")


def legend_below(ax: plt.Axes, columns: int = 3, gap: float = 0.16, **options) -> None:
    """Put the legend under the plot, where it can never cover the data.

    ``gap`` is the room for the axis labels, as a share of the plot's height.
    """
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -gap), ncols=columns, columnspacing=1.2, **options)


def percent_heatmap(
    ax: plt.Axes,
    values: np.ndarray,
    row_labels: Iterable[str],
    significant: np.ndarray | None = None,
    spread: float = 50,
):
    """Heatmap of percentages around a coin flip: blue above 50, red below, white at 50.

    Dots mark significant cells. ``spread`` sets the end of the colour scale (50 ± spread).
    """
    image = ax.imshow(
        values, aspect="auto", cmap="RdBu", vmin=50 - spread, vmax=50 + spread, interpolation="nearest"
    )
    ax.set_facecolor("#e6e6e6")  # empty cells
    row_labels = list(row_labels)
    ax.set_yticks(range(len(row_labels)), row_labels)
    if significant is not None:
        rows, columns = np.nonzero(significant)
        ax.scatter(columns, rows, s=9, color="white", edgecolor="black", linewidth=0.6, zorder=3)
    for side in ax.spines.values():
        side.set_visible(False)
    return image
