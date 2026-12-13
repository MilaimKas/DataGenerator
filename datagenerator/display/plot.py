"""Matplotlib drawing of a DAG, nodes layered by depth."""

from __future__ import annotations

from typing import TYPE_CHECKING

from datagenerator.core.mechanisms import InteractionTerm, ParentTerm

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from datagenerator.core.graph import DAG

CONTINUOUS_COLOR = "lightblue"
CATEGORICAL_COLOR = "palegreen"
INTERVENED_COLOR = "lightcoral"
HIGHLIGHT_COLOR = "gold"
INTERACTION_MARK = "\u00d7"  # multiplication sign, appended to labels of edges in an interaction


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


def node_positions(dag: DAG) -> dict[str, tuple[float, float]]:
    """Place nodes on a unit grid: one row per depth, roots on top.

    Within a row, nodes are ordered by the mean x position of their parents
    (barycentre heuristic), which reduces edge crossings.

    Parameters
    ----------
    dag : DAG
        The model.

    Returns
    -------
    dict of str to tuple of float
        (x, y) of every node; rows are one unit apart and centred on x = 0.
    """
    depths = node_depths(dag)
    rows: dict[int, list[str]] = {}
    for name, depth in depths.items():
        rows.setdefault(depth, []).append(name)

    positions: dict[str, tuple[float, float]] = {}
    for depth in sorted(rows):
        row = rows[depth]
        if depth > 0:
            # Parents are in earlier rows, so their positions are already known
            row.sort(key=lambda name: sum(positions[p][0] for p in dag.parents(name)) / len(dag.parents(name)))
        for index, name in enumerate(row):
            positions[name] = (index - (len(row) - 1) / 2, -float(depth))
    return positions


def edge_curvature(x1: float, y1: float, x2: float, y2: float) -> float:
    """Return the arc3 curvature of an edge drawn from (x1, y1) to (x2, y2).

    Edges between adjacent rows bend slightly. Edges that skip rows bend more and
    away from the layout centre (x = 0), so they go around the nodes in between.

    Parameters
    ----------
    x1, y1 : float
        Source position.
    x2, y2 : float
        Target position.

    Returns
    -------
    float
        The ``rad`` of matplotlib's ``arc3`` connection style.
    """
    if round(abs(y1 - y2)) <= 1:
        return 0.1
    # arc3 moves the curve's midpoint by rad / 2 * (dy, -dx); choose the sign of rad
    # so that the x shift, rad / 2 * dy, points away from the centre
    away_from_centre = 1.0 if (x1 + x2) / 2 >= 0 else -1.0
    direction = 1.0 if y2 - y1 > 0 else -1.0
    return 0.4 * away_from_centre * direction


def edge_terms(dag: DAG, source: str, target: str) -> tuple[list[ParentTerm], list[InteractionTerm]]:
    """Return the terms of ``target`` that read ``source``: main effects and interactions.

    Parameters
    ----------
    dag : DAG
        The model.
    source, target : str
        Parent and child of the edge.

    Returns
    -------
    tuple of (list of ParentTerm, list of InteractionTerm)
        Single-parent terms from ``source``, and interactions that include ``source``.
    """
    terms = dag.terms_of(target)
    main_effects = [term for term in terms if isinstance(term, ParentTerm) and term.parent == source]
    interactions = [term for term in terms if isinstance(term, InteractionTerm) and source in term.parents]
    return main_effects, interactions


def edge_label(dag: DAG, source: str, target: str) -> str:
    """Return a short label for an edge.

    The main effect's weight (or its number of category terms), followed by
    ``INTERACTION_MARK`` (a multiplication sign) if the parent also enters an
    interaction; only the mark for a parent without a main effect.
    """
    main_effects, interactions = edge_terms(dag, source, target)
    if len(main_effects) == 1 and main_effects[0].parent_category is None:
        label = f"{main_effects[0].weight:.2f}"
    elif main_effects:
        label = f"{len(main_effects)} terms"
    else:
        label = ""
    if interactions:
        label = f"{label} {INTERACTION_MARK}".strip()
    return label


def plot_dag(
    dag: DAG,
    figsize: tuple[float, float] = (8, 6),
    show_weights: bool = True,
    highlight: list[str] | None = None,
) -> tuple[Figure, Axes]:
    """Draw the DAG: roots on top, one row per depth.

    Continuous nodes are blue, categorical green, intervened red and
    highlighted nodes (e.g. a classification target) gold. An edge label ending
    in a multiplication sign marks a parent that enters an interaction; a dashed edge, a parent
    that enters only through interactions.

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
        from matplotlib.patches import FancyArrowPatch
    except ImportError:
        raise ImportError("matplotlib is required for plotting") from None

    highlight = highlight or []
    positions = node_positions(dag)

    figure, axes = plt.subplots(figsize=figsize)

    # Nodes: a rounded box sized to the name, so long names stay inside it
    boxes = {}
    for name, (x, y) in positions.items():
        node = dag.nodes[name]
        if name in highlight:
            color = HIGHLIGHT_COLOR
        elif node.intervention is not None:
            color = INTERVENED_COLOR
        else:
            color = CATEGORICAL_COLOR if node.is_categorical else CONTINUOUS_COLOR
        label = axes.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            zorder=2,
            bbox={"boxstyle": "round,pad=0.5", "facecolor": color, "edgecolor": "black", "linewidth": 1.5},
        )
        boxes[name] = label.get_bbox_patch()

    for target in dag.nodes:
        for source in dag.parents(target):
            (x1, y1), (x2, y2) = positions[source], positions[target]
            curvature = edge_curvature(x1, y1, x2, y2)
            # Drawn after the nodes (higher zorder), so the boxes are positioned when the
            # arrow is clipped to them: arrowheads stop at the box edge
            axes.add_patch(
                FancyArrowPatch(
                    (x1, y1),
                    (x2, y2),
                    patchA=boxes[source],
                    patchB=boxes[target],
                    arrowstyle="-|>",
                    mutation_scale=14,
                    color="gray",
                    linewidth=1.5,
                    # Dashed: the parent enters only through an interaction (no main effect)
                    linestyle="--" if not edge_terms(dag, source, target)[0] else "-",
                    connectionstyle=f"arc3,rad={curvature}",
                    zorder=3,
                )
            )
            if show_weights:
                # Midpoint of the arc3 quadratic Bezier: chord midpoint + rad/2 * (dy, -dx)
                label_x = (x1 + x2) / 2 + curvature / 2 * (y2 - y1)
                label_y = (y1 + y2) / 2 - curvature / 2 * (x2 - x1)
                axes.text(
                    label_x,
                    label_y,
                    edge_label(dag, source, target),
                    fontsize=8,
                    ha="center",
                    va="center",
                    zorder=4,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
                )

    x_values = [x for x, _ in positions.values()]
    y_values = [y for _, y in positions.values()]
    margin = 0.6
    axes.set_xlim(min(x_values, default=0) - margin, max(x_values, default=0) + margin)
    axes.set_ylim(min(y_values, default=0) - margin, max(y_values, default=0) + margin)
    axes.set_aspect("equal")  # keeps the arc3 label formula valid (it assumes equal x and y scales)
    axes.axis("off")
    axes.set_title("DAG Structure")
    figure.tight_layout()
    return figure, axes
