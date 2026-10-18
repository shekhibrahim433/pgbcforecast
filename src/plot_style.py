"""Publication style shared by every figure in the project.

Times New Roman, large fonts, no grid lines, vibrant colour-blind-checked
palette, and helpers that save each figure as 300 dpi PNG plus vector PDF.
"""

import warnings
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

# Categorical palette, always used in this order. Checked for colour-vision
# deficiency separation and contrast on a white background.
PALETTE = {
    "teal": "#00968F",
    "coral": "#E8603C",
    "purple": "#6A3FB5",
    "gold": "#B8860B",
    "blue": "#2E6FD8",
    "magenta": "#C2185B",
}
COLORS = list(PALETTE.values())
GREY = "#5F6368"
LIGHT_GREY = "#BDBDBD"

# Single-hue sequential map for heatmaps (light to dark teal)
SEQ_CMAP = LinearSegmentedColormap.from_list(
    "teal_seq", ["#F3FBFA", "#9ADBD4", "#00968F", "#00524D"])


def set_style(base_size=14):
    """Apply the project style. Call once at the top of every notebook."""
    installed = {f.name for f in font_manager.fontManager.ttflist}
    font = "Times New Roman" if "Times New Roman" in installed else "DejaVu Serif"
    if font != "Times New Roman":
        warnings.warn("Times New Roman not found, falling back to DejaVu Serif.")

    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": [font],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size + 1,
        "axes.labelsize": base_size + 1,
        "xtick.labelsize": base_size - 1,
        "ytick.labelsize": base_size - 1,
        "legend.fontsize": base_size - 2,
        "legend.frameon": False,
        "axes.grid": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.0,
        "axes.prop_cycle": mpl.cycler(color=COLORS),
        "lines.linewidth": 2.0,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "figure.dpi": 110,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,   # editable text in PDF
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    return font


def panel_label(ax, letter, x=-0.10, y=1.02, size=None):
    """Write a bold panel label such as (a) at the top left of an axis."""
    size = size or mpl.rcParams["font.size"] + 2
    ax.text(x, y, f"({letter})", transform=ax.transAxes, fontsize=size,
            fontweight="bold", va="bottom", ha="left")


def save_figure(fig, name, folder):
    """Save a figure as PNG (300 dpi) and PDF. Returns the PNG path."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    png = folder / f"{name}.png"
    fig.savefig(png)
    fig.savefig(folder / f"{name}.pdf")
    return png


def save_panels(fig, axes, name, folder, pad=0.04):
    """Save every axis of a multi-panel figure as its own file.

    Useful for re-arranging panels in PowerPoint. Each panel keeps its
    labels, ticks and panel letter.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    letters = "abcdefghijklmnopqrstuvwxyz"
    for letter, ax in zip(letters, axes):
        bbox = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
        bbox = bbox.padded(pad)  # pad in inches
        fig.savefig(folder / f"{name}_{letter}.png", bbox_inches=bbox)
        fig.savefig(folder / f"{name}_{letter}.pdf", bbox_inches=bbox)
