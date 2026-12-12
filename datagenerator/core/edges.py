"""Validation of edge arguments and construction of the corresponding terms.

An edge ``source -> target`` becomes one or more ``ParentTerm`` in the target's
mechanism. Which arguments are valid depends on whether each endpoint is
continuous or categorical (see ``DAG.add_edge``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from datagenerator.components.transforms import Transform, get_transform
from datagenerator.core.mechanisms import CategoricalMechanism, ParentTerm

if TYPE_CHECKING:
    from datagenerator.core.graph import DAG


def build_edge_terms(
    dag: DAG,
    source: str,
    target: str,
    weight: float | None,
    transform: Transform | str | None,
    transform_params: dict[str, Any],
    weights: dict[str, Any] | None,
    transforms: dict[str, Transform | str] | None,
) -> dict[str | None, list[ParentTerm]]:
    """Validate the arguments of an edge and build its terms, keyed by target category.

    Nothing is modified: the DAG adds the terms after this succeeds.

    Parameters
    ----------
    dag : DAG
        The graph the edge will be added to.
    source, target : str
        Parent and child names (missing nodes count as continuous).
    weight, transform, transform_params, weights, transforms
        As in ``DAG.add_edge``.

    Returns
    -------
    dict
        Terms per target category; the key is None for a continuous target.

    Raises
    ------
    ValueError
        If the arguments do not fit the kind of edge.
    """
    source_mechanism = _categorical_mechanism(dag, source)
    target_mechanism = _categorical_mechanism(dag, target)

    if source_mechanism is None and target_mechanism is None:
        if weights is not None or transforms is not None:
            raise ValueError(f"`weights`/`transforms` are only for categorical edges; {source} -> {target} is not.")
        resolved = _resolve_transform(transform, transform_params)
        return {None: [ParentTerm(source, 1.0 if weight is None else weight, resolved)]}

    if weight is not None or transform is not None:
        raise ValueError(
            f"Edge {source} -> {target} involves a categorical node: use per-category `weights` "
            "(and `transforms` for a continuous parent) instead of `weight`/`transform`."
        )
    if not weights:
        raise ValueError(f"Edge {source} -> {target} needs `weights` for at least one category.")
    if source_mechanism is not None and transforms is not None:
        raise ValueError("`transforms` are not used for a categorical parent: its indicator is 0 or 1.")

    if source_mechanism is not None and target_mechanism is None:  # categorical -> continuous
        _check_categories(weights, source_mechanism.categories, source)
        return {
            None: [
                ParentTerm(
                    source,
                    weight,
                    parent_category=category,
                    parent_category_code=source_mechanism.code_of(category),
                )
                for category, weight in weights.items()
            ]
        }

    if source_mechanism is None and target_mechanism is not None:  # continuous -> categorical
        transforms = transforms or {}
        _check_categories(weights, target_mechanism.categories, target)
        _check_categories(transforms, list(weights), f"{target} (categories with a weight)")
        return {
            category: [ParentTerm(source, weight, _resolve_transform(transforms.get(category), transform_params))]
            for category, weight in weights.items()
        }

    # categorical -> categorical: weights[parent_category][target_category]
    assert source_mechanism is not None and target_mechanism is not None  # other cases returned above
    _check_categories(weights, source_mechanism.categories, source)
    terms: dict[str | None, list[ParentTerm]] = {}
    for parent_category, row in weights.items():
        if not isinstance(row, dict):
            raise ValueError("Categorical -> categorical edges need `weights={parent_category: {category: w}}`.")
        _check_categories(row, target_mechanism.categories, target)
        for category, weight in row.items():
            code = source_mechanism.code_of(parent_category)
            terms.setdefault(category, []).append(
                ParentTerm(source, weight, parent_category=parent_category, parent_category_code=code)
            )
    if not terms:
        raise ValueError(f"Edge {source} -> {target} needs at least one weight in `weights`.")
    return terms


def _resolve_transform(transform: Transform | str | None, transform_params: dict[str, Any]) -> Transform:
    """Return a Transform instance from an instance, a name, or None (identity)."""
    if transform is None:
        return get_transform("identity")
    if isinstance(transform, str):
        return get_transform(transform, **transform_params)
    return transform


def _check_categories(keys: dict[str, Any], allowed: list[str], owner: str) -> None:
    """Raise if ``keys`` contains labels outside ``allowed``."""
    unknown = sorted(set(keys) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown categories {unknown} for '{owner}'. Options: {allowed}")


def _categorical_mechanism(dag: DAG, name: str) -> CategoricalMechanism | None:
    """Return the mechanism of ``name`` if it is an existing categorical node, else None."""
    node = dag.nodes.get(name)
    if node is not None and isinstance(node.mechanism, CategoricalMechanism):
        return node.mechanism
    return None
