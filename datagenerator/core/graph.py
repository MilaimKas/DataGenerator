"""Directed acyclic graph of a structural causal model.

The graph stores nodes only. Each node owns a mechanism (its structural
equation), and the parents of a node are read from its mechanism's terms, so
structure and equations cannot get out of step.
"""

from __future__ import annotations

import copy
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from datagenerator.components.noise import NoiseGenerator, noise_from_std
from datagenerator.components.transforms import Transform, get_transform
from datagenerator.core.edges import build_edge_terms, build_interaction_term

from .mechanisms import CategoricalMechanism, ContinuousMechanism, InteractionTerm, Link, Mechanism, ParentTerm, Term

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass
class Node:
    """A variable of the model: its name, its mechanism and its intervention.

    Attributes
    ----------
    name : str
        Unique name.
    mechanism : ContinuousMechanism or CategoricalMechanism
        Structural equation of the node.
    intervention : float, str or None
        Value fixed by ``do()`` (category label for categoricals); None if not intervened.
    """

    name: str
    mechanism: Mechanism
    intervention: float | str | None = None

    @property
    def is_categorical(self) -> bool:
        """Return True for a categorical node."""
        return isinstance(self.mechanism, CategoricalMechanism)


class DAG:
    """Directed acyclic graph of a structural causal model.

    Build it with ``add_node``, ``add_categorical_node`` and ``add_edge`` (all
    chainable), then sample from it with ``DataGenerator``.
    """

    def __init__(self) -> None:
        """Create an empty graph."""
        self.nodes: dict[str, Node] = {}

    # ------------------------------------------------------------------ nodes

    def add_node(
        self,
        name: str,
        noise: NoiseGenerator | None = None,
        noise_type: str = "gaussian",
        noise_std: float = 1.0,
        noise_params: dict[str, float] | None = None,
        output_transform: Transform | str | None = None,
    ) -> DAG:
        """Add a continuous node ``X = g(sum of parent terms + noise)``.

        Parameters
        ----------
        name : str
            Unique node name.
        noise : NoiseGenerator, optional
            Noise distribution; takes precedence over the other noise arguments.
        noise_type : {"gaussian", "uniform", "laplacian", "student_t"}
            Noise family, used when ``noise`` is None.
        noise_std : float
            Standard deviation of the noise, for every ``noise_type``.
        noise_params : dict, optional
            Extra parameters, e.g. ``{"df": 5}`` (Student-t), ``{"mean": 1.0}``
            (Gaussian) or ``{"low": 0, "high": 2}`` (uniform, overrides ``noise_std``).
        output_transform : Transform or str, optional
            Function ``g`` applied to the sum of terms and noise.

        Returns
        -------
        DAG
            Self, for chaining.
        """
        self._check_new_name(name)
        if noise is None:
            noise = noise_from_std(noise_type, noise_std, noise_params or {})
        if isinstance(output_transform, str):
            output_transform = get_transform(output_transform)
        self.nodes[name] = Node(name, ContinuousMechanism(noise=noise, output_transform=output_transform))
        return self

    def add_categorical_node(
        self,
        name: str,
        categories: list[str],
        probabilities: list[float] | None = None,
        link: Link = "logit",
    ) -> DAG:
        """Add a categorical node.

        Without parents the node follows ``probabilities`` exactly. With parents,
        ``probabilities`` is the baseline (the distribution when all parent terms
        are zero), not the marginal prevalence.

        Parameters
        ----------
        name : str
            Unique node name.
        categories : list of str
            Category labels (2 to 10).
        probabilities : list of float, optional
            Baseline probabilities; required for a root node, uniform if None.
        link : {"logit", "probit"}
            Softmax (any number of categories) or probit (two categories).

        Returns
        -------
        DAG
            Self, for chaining.
        """
        self._check_new_name(name)
        mechanism = CategoricalMechanism(categories=list(categories), probabilities=probabilities, link=link)
        self.nodes[name] = Node(name, mechanism)
        return self

    def is_categorical(self, name: str) -> bool:
        """Return True if ``name`` is a categorical node."""
        return name in self.nodes and self.nodes[name].is_categorical

    def _check_new_name(self, name: str) -> None:
        """Raise if ``name`` is already used."""
        if name in self.nodes:
            raise ValueError(f"Node '{name}' already exists.")

    # ------------------------------------------------------------------ edges

    def add_edge(
        self,
        source: str,
        target: str,
        weight: float | None = None,
        transform: Transform | str | None = None,
        transform_params: dict[str, Any] | None = None,
        weights: dict[str, float] | dict[str, dict[str, float]] | None = None,
        transforms: dict[str, Transform | str] | None = None,
    ) -> DAG:
        """Add the edge ``source -> target`` with its term(s) in the target's equation.

        Missing endpoints are created as continuous nodes with default noise.

        ==========================  =================================================
        edge                        arguments
        ==========================  =================================================
        continuous -> continuous    ``weight`` (default 1.0), ``transform``
        categorical -> continuous   ``weights={parent_category: w}``
        continuous -> categorical   ``weights={category: w}``, ``transforms={category: t}``
        categorical -> categorical  ``weights={parent_category: {category: w}}``
        ==========================  =================================================

        A categorical parent enters through the indicator ``1[parent == category]``;
        categories left out of ``weights`` are the reference (weight 0).

        Parameters
        ----------
        source, target : str
            Parent and child node names.
        weight : float, optional
            Weight of a continuous -> continuous edge.
        transform : Transform or str, optional
            Transform of a continuous -> continuous edge (identity if None).
        transform_params : dict, optional
            Parameters for transforms given by name.
        weights : dict, optional
            Per-category weights, required when an endpoint is categorical.
        transforms : dict, optional
            Per-category transforms of a continuous -> categorical edge.

        Returns
        -------
        DAG
            Self, for chaining.

        Raises
        ------
        ValueError
            If the edge exists, creates a cycle, or the arguments do not fit the edge.
        """
        if source == target:
            raise ValueError(f"Self-loop {source} -> {target} would create a cycle.")
        has_main_effect = target in self.nodes and any(
            isinstance(term, ParentTerm) and term.parent == source for term in self.terms_of(target)
        )
        if has_main_effect:
            raise ValueError(
                f"Edge {source} -> {target} already exists. Combine effects in one transform "
                "(e.g. PolynomialTransform(degrees=[1, 2]) or CustomTransform) instead."
            )
        terms_by_category = build_edge_terms(
            self, source, target, weight, transform, transform_params or {}, weights, transforms
        )

        self._add_terms([source], target, terms_by_category, f"edge {source} -> {target}")
        return self

    def add_interaction(
        self,
        parents: list[str],
        target: str,
        weight: float = 1.0,
        transforms: dict[str, Transform | str] | None = None,
        parent_categories: dict[str, str] | None = None,
        category: str | None = None,
    ) -> DAG:
        """Add the product ``weight * f1(P1) * f2(P2) * ...`` to the equation of ``target``.

        Every parent becomes a parent of ``target`` in the graph (an edge
        ``P -> target``), but no main effect is added: ``Y = X + Z + X * Z`` needs
        ``add_edge("X", "Y")``, ``add_edge("Z", "Y")`` and this interaction.
        Missing parents and target are created as continuous nodes with default noise.

        Parameters
        ----------
        parents : list of str
            At least two distinct parent names, multiplied in this order.
        target : str
            Node whose equation receives the term.
        weight : float
            Weight of the product.
        transforms : dict of str to Transform or str, optional
            Transform of each continuous parent's factor (identity if left out).
        parent_categories : dict of str to str, optional
            For each categorical parent, the category whose indicator
            ``1[parent == category]`` enters the product (required).
        category : str, optional
            For a categorical target, the category whose score gets the term (required).

        Returns
        -------
        DAG
            Self, for chaining.

        Raises
        ------
        ValueError
            If the same interaction exists, a cycle would appear, or the arguments
            do not fit the parents or the target.
        """
        term = build_interaction_term(self, parents, target, weight, transforms, parent_categories, category)
        if target in self.nodes:
            mechanism = self.nodes[target].mechanism
            # Same factors in another category's score are a different term, so compare within one score
            # (build_interaction_term guarantees `category` for a categorical target)
            if isinstance(mechanism, CategoricalMechanism):
                existing = mechanism.terms[str(category)]
            else:
                existing = mechanism.terms
            new_factors = self._factor_key(term)
            if any(isinstance(other, InteractionTerm) and self._factor_key(other) == new_factors for other in existing):
                raise ValueError(f"The interaction {term.notation()} already exists in the equation of '{target}'.")
        self._add_terms(parents, target, {category: [term]}, f"interaction {' * '.join(parents)} -> {target}")
        return self

    @staticmethod
    def _factor_key(term: InteractionTerm) -> list[tuple[str, str | None, Transform]]:
        """Return the factors of an interaction as (parent, indicator category, transform), sorted by parent.

        Parents of one interaction are distinct, so sorting makes ``X * Z`` and ``Z * X``
        equal. Transforms are compared as objects (all their parameters, or the same
        function for a ``CustomTransform``), not by their printed notation, which can
        omit parameters.
        """
        return sorted(
            ((factor.parent, factor.parent_category, factor.transform) for factor in term.factors),
            key=lambda factor: factor[0],
        )

    def _add_terms(
        self,
        parents: list[str],
        target: str,
        terms_by_category: Mapping[str | None, Sequence[Term]],
        description: str,
    ) -> None:
        """Create missing nodes, add the terms to ``target`` and undo it if a cycle appears."""
        created = [name for name in dict.fromkeys([*parents, target]) if name not in self.nodes]
        for name in created:
            self.add_node(name)
        mechanism = self.nodes[target].mechanism
        for category, terms in terms_by_category.items():
            for term in terms:
                mechanism.add_term(term, category)
        try:
            self.topological_order()
        except ValueError as error:
            # Roll back completely: the terms just added, then the nodes just created
            for category, terms in terms_by_category.items():
                for term in terms:
                    mechanism.remove_term(term, category)
            for name in created:
                del self.nodes[name]
            raise ValueError(f"Adding {description} would create a cycle.") from error

    # -------------------------------------------------------------- structure

    def terms_of(self, name: str) -> list[Term]:
        """Return every parent term in the equation of node ``name``."""
        mechanism = self.nodes[name].mechanism
        return mechanism.all_terms if isinstance(mechanism, CategoricalMechanism) else list(mechanism.terms)

    def parents(self, name: str) -> list[str]:
        """Return the parents of a node, in the order their edges were added."""
        # An interaction term contributes all of its parents
        return list(dict.fromkeys(parent for term in self.terms_of(name) for parent in term.parents))

    def children(self, name: str) -> list[str]:
        """Return the children of a node."""
        return [child for child in self.nodes if name in self.parents(child)]

    def topological_order(self) -> list[str]:
        """Return the nodes ordered parents-first (Kahn's algorithm).

        Recomputed on every call, so it always reflects the current terms.

        Raises
        ------
        ValueError
            If the graph contains a cycle.
        """
        parents = {name: self.parents(name) for name in self.nodes}
        remaining_parents = {name: len(parent_list) for name, parent_list in parents.items()}
        children: dict[str, list[str]] = {name: [] for name in self.nodes}
        for name, parent_list in parents.items():
            for parent in parent_list:
                children[parent].append(name)

        queue = deque(name for name, count in remaining_parents.items() if count == 0)
        order: list[str] = []
        while queue:
            name = queue.popleft()
            order.append(name)
            for child in children[name]:
                remaining_parents[child] -= 1
                if remaining_parents[child] == 0:
                    queue.append(child)
        if len(order) != len(self.nodes):
            raise ValueError("Graph contains a cycle.")
        return order

    # ---------------------------------------------------------- interventions

    def check_intervention(self, name: str, value: float | str) -> None:
        """Raise if ``do(name = value)`` is not valid; change nothing."""
        if name not in self.nodes:
            raise ValueError(f"Node '{name}' not in DAG.")
        self.nodes[name].mechanism.constant(value, 1)  # raises on a wrong value

    def intervene(self, name: str, value: float | str) -> DAG:
        """Fix a node to a value, ``do(name = value)``, until cleared.

        Parameters
        ----------
        name : str
            Node to intervene on.
        value : float or str
            Number for a continuous node, category label for a categorical one.

        Returns
        -------
        DAG
            Self, for chaining.
        """
        self.check_intervention(name, value)
        self.nodes[name].intervention = value
        return self

    def clear_interventions(self) -> DAG:
        """Remove all interventions."""
        for node in self.nodes.values():
            node.intervention = None
        return self

    # ---------------------------------------------------------------- display

    def copy(self) -> DAG:
        """Return a deep copy."""
        return copy.deepcopy(self)

    def describe(self) -> str:
        """Return a readable description of nodes, terms and noise."""
        from datagenerator.display.text import describe

        return describe(self)

    def show_equations(self) -> str:
        """Return the structural equations in mathematical notation."""
        from datagenerator.display.text import show_equations

        return show_equations(self)

    def to_ascii(self) -> str:
        """Return the edges as ASCII arrows."""
        from datagenerator.display.text import to_ascii

        return to_ascii(self)

    def plot(
        self,
        figsize: tuple[float, float] = (8, 6),
        show_weights: bool = True,
        highlight: list[str] | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the graph with matplotlib (see ``datagenerator.display.plot.plot_dag``)."""
        from datagenerator.display.plot import plot_dag

        return plot_dag(self, figsize=figsize, show_weights=show_weights, highlight=highlight)

    def __repr__(self) -> str:
        n_edges = sum(len(self.parents(name)) for name in self.nodes)
        return f"DAG(nodes={len(self.nodes)}, edges={n_edges})"
