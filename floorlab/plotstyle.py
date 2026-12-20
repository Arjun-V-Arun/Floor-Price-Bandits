"""One place for figure styling, so every chart in the repo reads the same way.

Colours are a fixed categorical order (validated for colour-blind separation),
assigned to a policy by name, never by rank, so a policy keeps its colour in
every figure.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
INK_SECONDARY = "#666666"
GRID = "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

POLICY_COLOURS = {
    "No floor": "#9c9c9c",
    "Hand-set $0.50": "#666666",
    "Best static floor": "#191919",
    "Epsilon-greedy": SERIES[3],
    "UCB": SERIES[1],
    "Thompson sampling": SERIES[0],
    "Discounted TS": SERIES[6],
    "Predicted floor (shared k)": SERIES[2],
    "Predicted floor (per format)": SERIES[5],
    "Predicted floor (adaptive)": SERIES[4],
}


def apply() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 130,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.edgecolor": INK_SECONDARY,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SECONDARY,
            "ytick.color": INK_SECONDARY,
            "lines.linewidth": 2.0,
            "legend.frameon": False,
            "legend.labelcolor": INK,
        }
    )


def colour(name: str, fallback_index: int = 0) -> str:
    return POLICY_COLOURS.get(name, SERIES[fallback_index % len(SERIES)])


def label_line_ends(ax, items, min_gap_frac: float = 0.06) -> None:
    """Write each series name at the right end of its line, nudged apart so names never overlap.

    items: list of (name, x_end, y_end, colour). A short dash in the series colour sits before
    each name, so identity never depends on position alone.
    """
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * min_gap_frac
    placed = []
    for name, x, y, col in sorted(items, key=lambda it: it[2]):
        y_text = y if not placed else max(y, placed[-1] + gap)
        placed.append(y_text)
        ax.annotate("\u2014", (x, y_text), xytext=(0, 0), textcoords="offset points", va="center",
                    color=col, fontsize=11, fontweight="bold", annotation_clip=False)
        ax.annotate(name, (x, y_text), xytext=(14, 0), textcoords="offset points", va="center",
                    color=INK, fontsize=9, annotation_clip=False)
