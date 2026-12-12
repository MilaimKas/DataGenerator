"""Random models: random DAGs and random classification problems (all seeded)."""

from __future__ import annotations

from typing import Literal

import numpy as np

from datagenerator.components.transforms import Transform, get_transform, transforms_available
from datagenerator.core.graph import DAG

from .classification import ClassificationDataGenerator, FeatureSpec

DEFAULT_RANDOM_TRANSFORMS: tuple[str, ...] = ("quadratic", "tanh", "sigmoid", "relu")


def create_random_dag(
    n_nodes: int,
    edge_probability: float = 0.3,
    weight_range: tuple[float, float] = (-1.0, 1.0),
    noise_std: float = 1.0,
    seed: int | None = None,
    node_names: list[str] | None = None,
    use_transform: bool = False,
) -> DAG:
    """Create a random DAG; edges only go from earlier to later nodes, so it is acyclic.

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    edge_probability : float
        Probability of each possible edge.
    weight_range : tuple of float
        Uniform range of edge weights.
    noise_std : float
        Noise standard deviation of every node.
    seed : int, optional
        Random seed; the same seed gives the same DAG.
    node_names : list of str, optional
        Node names (default ``X0, X1, ...``).
    use_transform : bool
        Draw each edge's transform from ``transforms_available`` (else linear).

    Returns
    -------
    DAG
        The random DAG.
    """
    rng = np.random.default_rng(seed)
    names = node_names or [f"X{i}" for i in range(n_nodes)]
    dag = DAG()
    for name in names:
        dag.add_node(name, noise_std=noise_std)
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < edge_probability:
                weight = rng.uniform(*weight_range)
                transform = str(rng.choice(list(transforms_available))) if use_transform else "linear"
                dag.add_edge(names[i], names[j], weight=weight, transform=get_transform(transform))
    return dag


def _random_sign(rng: np.random.Generator) -> float:
    """Return +1 or -1 with equal probability."""
    return 1.0 if rng.random() < 0.5 else -1.0


def _random_parents(
    index: int,
    names: list[str],
    rng: np.random.Generator,
    connectivity: float,
    weight_range: tuple[float, float],
    nonlinear_prob: float,
    transforms: list[str],
) -> tuple[list[str], list[float], list[str | Transform]]:
    """Draw the parents of feature ``index`` among the earlier features."""
    parents: list[str] = []
    weights: list[float] = []
    parent_transforms: list[str | Transform] = []
    for earlier in names[:index]:
        if rng.random() < connectivity:
            parents.append(earlier)
            weights.append(_random_sign(rng) * rng.uniform(*weight_range))
            parent_transforms.append(str(rng.choice(transforms)) if rng.random() < nonlinear_prob else "linear")
    return parents, weights, parent_transforms


def create_random_classification(
    n_features: int = 6,
    n_informative: int = 4,
    n_direct_to_y: int = 2,
    connectivity: float = 0.3,
    class_balance: float = 0.5,
    mode: Literal["generative", "causal"] = "generative",
    weight_range: tuple[float, float] = (0.5, 1.5),
    weight_to_y_range: tuple[float, float] = (0.5, 2.0),
    loc_shift_range: tuple[float, float] = (0.5, 2.0),
    noise_std_range: tuple[float, float] = (0.5, 1.5),
    nonlinear_prob: float = 0.2,
    available_transforms: list[str] | None = None,
    link_function: Literal["logistic", "probit"] = "logistic",
    label_noise: float = 0.0,
    seed: int | None = None,
) -> ClassificationDataGenerator:
    """Create a classification generator with a random feature structure.

    Parameters
    ----------
    n_features : int
        Total number of features (informative + noise).
    n_informative : int
        Number of informative features.
    n_direct_to_y : int
        Informative features linked to y (shift by class, or weight to y).
    connectivity : float
        Probability of an edge between two informative features.
    class_balance : float
        Target ``P(y=1)``.
    mode : {"generative", "causal"}
        Direction between y and the features.
    weight_range : tuple of float
        Range of feature-to-feature weights (random sign).
    weight_to_y_range : tuple of float
        Causal mode: range of feature-to-y weights (random sign).
    loc_shift_range : tuple of float
        Generative mode: range of class shifts.
    noise_std_range : tuple of float
        Range of noise standard deviations.
    nonlinear_prob : float
        Probability that an edge (or a feature's output) gets a non-linear transform.
    available_transforms : list of str, optional
        Transform names to draw from.
    link_function : {"logistic", "probit"}
        Causal mode link.
    label_noise : float
        Probability of flipping the label.
    seed : int, optional
        Random seed; the same seed gives the same generator.

    Returns
    -------
    ClassificationDataGenerator
        The configured generator.
    """
    if n_informative > n_features:
        raise ValueError("n_informative cannot exceed n_features")
    if n_direct_to_y > n_informative:
        raise ValueError("n_direct_to_y cannot exceed n_informative")
    rng = np.random.default_rng(seed)
    transforms = list(available_transforms or DEFAULT_RANDOM_TRANSFORMS)
    names = [f"f{i}" for i in range(n_informative)]
    direct_to_y = set(rng.choice(n_informative, size=n_direct_to_y, replace=False).tolist())

    specs: list[FeatureSpec] = []
    for index, name in enumerate(names):
        parents, weights, parent_transforms = _random_parents(
            index, names, rng, connectivity, weight_range, nonlinear_prob, transforms
        )
        noise_std = rng.uniform(*noise_std_range)
        output_transform = str(rng.choice(transforms)) if rng.random() < nonlinear_prob * 0.5 else None
        loc_by_class, weight_to_y, transform_to_y = (0.0, 0.0), 0.0, None
        if index in direct_to_y and mode == "generative":
            shift = rng.uniform(*loc_shift_range)
            loc_by_class = (0.0, shift) if rng.random() < 0.5 else (shift, 0.0)
        elif index in direct_to_y:
            weight_to_y = _random_sign(rng) * rng.uniform(*weight_to_y_range)
            transform_to_y = str(rng.choice(transforms)) if rng.random() < nonlinear_prob else None
        specs.append(
            FeatureSpec(
                name=name,
                loc_by_class=loc_by_class,
                weight_to_y=weight_to_y,
                transform_to_y=transform_to_y,
                noise_std=noise_std,
                parents=parents,
                parent_weights=weights,
                parent_transforms=parent_transforms,
                output_transform=output_transform,
            )
        )

    return ClassificationDataGenerator(
        mode=mode,
        class_balance=class_balance,
        feature_specs=specs,
        n_noise_features=n_features - n_informative,
        noise_feature_std=rng.uniform(*noise_std_range),
        link_function=link_function,
        label_noise=label_noise,
        seed=seed,
    )
