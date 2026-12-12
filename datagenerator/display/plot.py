"""Matplotlib drawing of a DAG, nodes layered by depth."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from datagenerator.core.graph import DAG

CONTINUOUS_COLOR = "lightblue"
CATEGORICAL_COLOR = "palegreen"
INTERVENED_COLOR = "lightcoral"
HIGHLIGHT_COLOR = "gold"


def node_depths(dag: DAG) -> dict[str, int]:
    """Return each node's depth: 0 for roots, else 1 + the deepest parent.

    Parameters
    ----------
    dag : DAG
        The model.

    Returns
    -------
    dict of str to int
        Depth of every node.
    """
    depths: dict[str, int] = {}
    for name in dag.topological_order():
        parents = dag.parents(name)
        depths[name] = max((depths[parent] + 1 for parent in parents), default=0)
    return depths


def edge_label(dag: DAG, source: str, target: str) -> str:
    """Return a short label for an edge: its weight, or the number of category terms."""
    terms = [term for term in dag.terms_of(target) if term.parent == source]
    if len(terms) == 1 and terms[0].parent_category is None:
        return f"{terms[0].weight:.2f}"
    return f"{len(terms)} terms"


def plot_dag(
    dag: DAG,
    figsize: tuple[float, float] = (8, 6),
    show_weights: bool = True,
    highlight: list[str] | None = None,
) -> tuple[Figure, Axes]:
    """Draw the DAG: roots on top, one row per depth.

    Continuous nodes are blue, categorical green, intervened red and
    highlighted nodes (e.g. a classification target) gold.

    Parameters
    ----------
    dag : DAG
        The model.
    figsize : tuple of float
        Figure size in inches.
    show_weights : bool
        Write edge weights (or the number of category terms) on the edges.
    highlight : list of str, optional
        Nodes drawn in the highlight color.

    Returns
    -------
    tuple of (Figure, Axes)
        The matplotlib figure and axes.
    """
    try:
        import matplotlib.pyplot as plt
        from matplotlib.patches import Circle
    except ImportError:
        raise ImportError("matplotlib is required for plotting") from None

    highlight = highlight or []
    depths = node_depths(dag)
    max_depth = max(depths.values(), default=0)
    rows: dict[int, list[str]] = {}
    for name, depth in depths.items():
        rows.setdefault(depth, []).append(name)
    # Spread each row horizontally; rows from top (depth 0) to bottom
    positions = {
        name: ((index + 0.5) / len(row), 1 - depth / (max_depth + 1) if max_depth else 0.5)
        for depth, row in rows.items()
        for index, name in enumerate(row)
    }

    figure, axes = plt.subplots(figsize=figsize)
    for target in dag.nodes:
        for source in dag.parents(target):
            (x1, y1), (x2, y2) = positions[source], positions[target]
            axes.annotate(
                "",
                xy=(x2, y2),
                xytext=(x1, y1),
                arrowprops={"arrowstyle": "->", "color": "gray", "lw": 1.5, "connectionstyle": "arc3,rad=0.1"},
            )
            if show_weights:
                axes.text((x1 + x2) / 2 + 0.02, (y1 + y2) / 2, edge_label(dag, source, target), fontsize=8)

    for name, (x, y) in positions.items():
        node = dag.nodes[name]
        if name in highlight:
            color = HIGHLIGHT_COLOR
        elif node.intervention is not None:
            color = INTERVENED_COLOR
        else:
            color = CATEGORICAL_COLOR if node.is_categorical else CONTINUOUS_COLOR
        axes.add_patch(Circle((x, y), 0.05, color=color, ec="black", lw=2, zorder=10))
        axes.text(x, y, name, ha="center", va="center", fontsize=10, fontweight="bold", zorder=11)

    axes.set_xlim(-0.1, 1.1)
    axes.set_ylim(-0.1, 1.1)
    axes.set_aspect("equal")
    axes.axis("off")
    axes.set_title("DAG Structure")
    plt.tight_layout()
    return figure, axes
