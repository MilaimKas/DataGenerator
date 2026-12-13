"""Text views of a DAG: description, structural equations and ASCII edges."""

from __future__ import annotations

from typing import TYPE_CHECKING

from datagenerator.core.mechanisms import CategoricalMechanism

if TYPE_CHECKING:
    from datagenerator.core.graph import DAG


def describe(dag: DAG) -> str:
    """Describe every node: kind, parents, terms, noise and intervention.

    Parameters
    ----------
    dag : DAG
        The model.

    Returns
    -------
    str
        Multi-line description, nodes in topological order.
    """
    n_edges = sum(len(dag.parents(name)) for name in dag.nodes)
    lines = [f"DAG with {len(dag.nodes)} nodes and {n_edges} edges", "=" * 40]
    for name in dag.topological_order():
        node = dag.nodes[name]
        mechanism = node.mechanism
        parents = dag.parents(name)
        parent_text = f" <- {', '.join(parents)}" if parents else " (root)"
        if isinstance(mechanism, CategoricalMechanism):
            lines.append(f"\n{name} [categorical {mechanism.categories}, link={mechanism.link}]{parent_text}")
            if mechanism.probabilities is not None:
                label = "baseline probabilities" if parents else "probabilities"
                lines.append(f"  {label}: {mechanism.probabilities}")
            if mechanism.intercepts is not None:
                lines.append(f"  intercepts (scores): {mechanism.intercepts}")
            for category in mechanism.categories:
                for term in mechanism.terms[category]:
                    lines.append(f"  score_{category} += {term.notation()}")
        else:
            lines.append(f"\n{name} [continuous]{parent_text}")
            for term in mechanism.terms:
                lines.append(f"  + {term.notation()}")
            lines.append(f"  noise: {mechanism.noise.math_notation()}")
            if mechanism.output_transform is not None:
                lines.append(f"  output transform: {mechanism.output_transform}")
        if node.intervention is not None:
            lines.append(f"  INTERVENED: {node.intervention}")
    return "\n".join(lines)


def show_equations(dag: DAG) -> str:
    """Return the structural equation of every node, in topological order.

    Parameters
    ----------
    dag : DAG
        The model.

    Returns
    -------
    str
        One equation (or equation block) per node.
    """
    lines = ["Structural Equations:", "=" * 40]
    for name in dag.topological_order():
        node = dag.nodes[name]
        if node.intervention is not None:
            lines.append(f"{name} = {node.intervention}  [intervened]")
        else:
            lines.append(node.mechanism.equation(name))
    return "\n".join(lines)


def to_ascii(dag: DAG) -> str:
    """Return every edge term as an ASCII arrow, e.g. ``X --(0.80 * X)--> Y``.

    Parameters
    ----------
    dag : DAG
        The model.

    Returns
    -------
    str
        One line per term (an interaction shows all its parents); isolated nodes
        listed when there are no edges.
    """
    lines: list[str] = []
    for name in dag.topological_order():
        mechanism = dag.nodes[name].mechanism
        if isinstance(mechanism, CategoricalMechanism):
            for category in mechanism.categories:
                for term in mechanism.terms[category]:
                    lines.append(f"  {' * '.join(term.parents)} --({term.notation()})--> {name}[{category}]")
        else:
            for term in mechanism.terms:
                # An interaction lists all its parents: "X * Z --(-1.50 * X * Z)--> Y"
                lines.append(f"  {' * '.join(term.parents)} --({term.notation()})--> {name}")
    if not lines:
        lines = [f"  {name} (isolated)" for name in dag.topological_order()]
    return "DAG:\n" + "\n".join(lines)
