"""UI helpers for NeuroScan Streamlit application.

Pure functions with zero Streamlit dependencies:
- Grid-based top-attention block selection
- Outer boundary outline computation for union of grid blocks
- 'No tumor' class identification
- Multi-panel figure generation
- Dark-theme class scores horizontal bar chart
"""
from typing import Dict, List, Set, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
from PIL import Image


def is_no_tumor_class(class_name: str) -> bool:
    """Identify if class_name represents the non-neoplastic class without hardcoded indices."""
    return class_name.strip().lower().replace(" ", "").replace("_", "") == "notumor"


def get_top_attention_blocks(
    heatmap: np.ndarray,
    block_size: int = 16,
    top_n: int = 6,
) -> List[Dict]:
    """Split 128x128 heatmap into 16x16 blocks (8x8 = 64 blocks) and select top n blocks.
    
    Tie-breaking is deterministic by lower flat block index (r * grid_cols + c).
    Returns list of dicts with keys: 'r', 'c', 'flat_index', 'score'.
    """
    if heatmap.shape != (128, 128):
        raise ValueError(f"Expected heatmap shape (128, 128), got {heatmap.shape}")

    grid_rows = 128 // block_size
    grid_cols = 128 // block_size

    candidates = []
    for r in range(grid_rows):
        for c in range(grid_cols):
            flat_index = r * grid_cols + c
            sub = heatmap[r * block_size : (r + 1) * block_size, c * block_size : (c + 1) * block_size]
            score = float(np.mean(sub))
            candidates.append({
                "r": r,
                "c": c,
                "flat_index": flat_index,
                "score": score,
            })

    # Sort descending by score, ascending by flat_index on ties
    candidates.sort(key=lambda item: (-item["score"], item["flat_index"]))
    return candidates[:top_n]


def get_outline_segments(
    selected_blocks: List[Dict],
    block_size: int = 16,
) -> List[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """Compute outer boundary segments for the union of selected blocks.
    
    An edge is on the outer boundary iff it is not shared with another
    selected block in the union.
    Coordinates align with Matplotlib imshow pixel extent [-0.5, 127.5].
    """
    selected_set: Set[Tuple[int, int]] = {(b["r"], b["c"]) for b in selected_blocks}
    segments = []

    for r, c in selected_set:
        x_left = c * block_size - 0.5
        x_right = (c + 1) * block_size - 0.5
        y_top = r * block_size - 0.5
        y_bottom = (r + 1) * block_size - 0.5

        # Top edge (outer if neighbor above is not selected)
        if (r - 1, c) not in selected_set:
            segments.append(((x_left, y_top), (x_right, y_top)))
        # Bottom edge (outer if neighbor below is not selected)
        if (r + 1, c) not in selected_set:
            segments.append(((x_left, y_bottom), (x_right, y_bottom)))
        # Left edge (outer if neighbor to left is not selected)
        if (r, c - 1) not in selected_set:
            segments.append(((x_left, y_top), (x_left, y_bottom)))
        # Right edge (outer if neighbor to right is not selected)
        if (r, c + 1) not in selected_set:
            segments.append(((x_right, y_top), (x_right, y_bottom)))

    return segments


def create_attention_figure(
    processed_image: Image.Image,
    heatmap: np.ndarray,
    draw_outline: bool = True,
    block_size: int = 16,
    top_n: int = 6,
    outline_color: str = "white",
    outline_width: float = 2.0,
) -> Tuple[plt.Figure, List[Dict]]:
    """Create Matplotlib figure for Panel 3 with preprocessed image, jet overlay, and optional outline."""
    gray = np.asarray(processed_image.convert("L"))
    fig, ax = plt.subplots(figsize=(5, 5), facecolor="#0B1220")
    ax.set_facecolor("#0B1220")
    ax.imshow(gray, cmap="gray")
    ax.imshow(heatmap, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)

    selected_blocks = get_top_attention_blocks(heatmap, block_size=block_size, top_n=top_n)
    if draw_outline and len(selected_blocks) > 0:
        segments = get_outline_segments(selected_blocks, block_size=block_size)
        lc = LineCollection(segments, colors=outline_color, linewidths=outline_width)
        ax.add_collection(lc)

    ax.set_axis_off()
    fig.tight_layout(pad=0)
    return fig, selected_blocks


def create_three_panel_figure(
    source_image: Image.Image,
    processed_image: Image.Image,
    heatmap: np.ndarray,
    draw_outline: bool = True,
    block_size: int = 16,
    top_n: int = 6,
    outline_color: str = "white",
    outline_width: float = 2.0,
) -> Tuple[plt.Figure, List[Dict]]:
    """Create a unified three-panel figure (Panel 1: Upload, Panel 2: Model input, Panel 3: Attention view)."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), facecolor="#0B1220")

    # Panel 1: Uploaded scan
    axes[0].set_facecolor("#0B1220")
    axes[0].imshow(source_image)
    axes[0].set_title("Uploaded scan", fontsize=11, color="#E6EDF7")
    axes[0].set_axis_off()

    # Panel 2: Model input (preprocessed, 128x128)
    axes[1].set_facecolor("#0B1220")
    axes[1].imshow(processed_image.convert("L"), cmap="gray")
    axes[1].set_title("Model input (preprocessed, 128x128)", fontsize=11, color="#E6EDF7")
    axes[1].set_axis_off()

    # Panel 3: Highest model attention
    axes[2].set_facecolor("#0B1220")
    gray = np.asarray(processed_image.convert("L"))
    axes[2].imshow(gray, cmap="gray")
    axes[2].imshow(heatmap, cmap="jet", alpha=0.42, vmin=0.0, vmax=1.0)

    selected_blocks = get_top_attention_blocks(heatmap, block_size=block_size, top_n=top_n)
    if draw_outline and len(selected_blocks) > 0:
        segments = get_outline_segments(selected_blocks, block_size=block_size)
        lc = LineCollection(segments, colors=outline_color, linewidths=outline_width)
        axes[2].add_collection(lc)

    axes[2].set_title("Highest model attention", fontsize=11, color="#E6EDF7")
    axes[2].set_axis_off()

    fig.tight_layout()
    return fig, selected_blocks


def create_scores_figure(
    class_names: List[str],
    scores: np.ndarray,
    colors: List[str] = None,
) -> plt.Figure:
    """Create dark-compatible horizontal bar chart of the 4 class scores.
    
    Uses 4 distinguishable shades that are NOT red or green:
    Blue #6C8EF5, Violet #B58CF0, Slate #8FA3BF, Sand #E0C27A.
    """
    if colors is None:
        colors = ["#6C8EF5", "#B58CF0", "#8FA3BF", "#E0C27A"]
    fig, ax = plt.subplots(figsize=(7, 2.4), facecolor="#0B1220")
    ax.set_facecolor("#0B1220")
    y_pos = np.arange(len(class_names))
    bars = ax.barh(y_pos, [float(s) * 100 for s in scores], color=colors, height=0.55, edgecolor="none")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, color="#E6EDF7", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 105)
    ax.set_xlabel("Model score (%)", color="#8FA3BF", fontsize=9)
    ax.tick_params(axis="x", colors="#8FA3BF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2B3853")
    ax.spines["bottom"].set_color("#2B3853")
    for bar, s in zip(bars, scores):
        width = bar.get_width()
        ax.text(width + 1.5, bar.get_y() + bar.get_height() / 2, f"{float(s) * 100:.2f}%",
                va="center", color="#E6EDF7", fontsize=9, fontweight="bold")
    fig.tight_layout()
    return fig
