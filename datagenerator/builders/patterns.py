"""Utility functions for creating common DAG patterns."""

from __future__ import annotations

from datagenerator.components.transforms import Transform
from datagenerator.core.graph import DAG


def create_chain(
    n_nodes: int,
    weights: list[float] | None = None,
    transforms: list[str] | list[Transform] | None = None,
    noise_std: float = 1.0,
    names: list[str] | None = None,
) -> DAG:
    """
    Create a chain DAG: X1 -> X2 -> ... -> Xn.

    Parameters
    ----------
    n_nodes : int
        Number of nodes in the chain
    weights : list[float] | None
        Edge weights (length n_nodes - 1)
    transforms : list[str] | list[Transform] | None
        Edge transforms (length n_nodes - 1)
    noise_std : float
        Noise standard deviation for all nodes
    names : list[str] | None
        Custom node names

    Returns
    -------
    DAG
        DAG with chain structure
    """
    dag = DAG()
    names = names or [f"X{i}" for i in range(n_nodes)]
    weights = weights or [1.0] * (n_nodes - 1)
    if transforms is None:
        transforms = ["linear"] * (n_nodes - 1)

    for name in names:
        dag.add_node(name, noise_std=noise_std)

    for i in range(n_nodes - 1):
        dag.add_edge(names[i], names[i + 1], weight=weights[i], transform=transforms[i])

    return dag


def create_fork(
    n_children: int = 2,
    confounder_name: str = "Z",
    child_names: list[str] | None = None,
    weights: list[float] | None = None,
    transforms: list[str] | list[Transform] | None = None,
    noise_std: float = 1.0,
) -> DAG:
    """
    Create a fork DAG (common cause): Z -> X1, Z -> X2, ..., Z -> Xn.

    This creates confounding between the children.

    Parameters
    ----------
    n_children : int
        Number of child nodes
    confounder_name : str
        Name of the confounder node
    child_names : list[str] | None
        Names for child nodes
    weights : list[float] | None
        Edge weights
    transforms : list[str] | list[Transform] | None
        Edge transforms
    noise_std : float
        Noise standard deviation

    Returns
    -------
    DAG
        DAG with fork structure
    """
    dag = DAG()
    child_names = child_names or [f"X{i}" for i in range(n_children)]
    weights = weights or [1.0] * n_children
    transforms = transforms or ["linear"] * n_children

    dag.add_node(confounder_name, noise_std=noise_std)
    for i, name in enumerate(child_names):
        dag.add_node(name, noise_std=noise_std)
        dag.add_edge(confounder_name, name, weight=weights[i], transform=transforms[i])

    return dag


def create_collider(
    n_parents: int = 2,
    collider_name: str = "Y",
    parent_names: list[str] | None = None,
    weights: list[float] | None = None,
    transforms: list[str] | list[Transform] | None = None,
    noise_std: float = 1.0,
) -> DAG:
    """
    Create a collider DAG: X1 -> Y, X2 -> Y, ..., Xn -> Y.

    Parents are marginally independent but conditionally dependent given Y.

    Parameters
    ----------
    n_parents : int
        Number of parent nodes
    collider_name : str
        Name of the collider node
    parent_names : list[str] | None
        Names for parent nodes
    weights : list[float] | None
        Edge weights
    transforms : list[str] | list[Transform] | None
        Edge transforms
    noise_std : float
        Noise standard deviation

    Returns
    -------
    DAG
        DAG with collider structure
    """
    dag = DAG()
    parent_names = parent_names or [f"X{i}" for i in range(n_parents)]
    weights = weights or [1.0] * n_parents
    transforms = transforms or ["linear"] * n_parents

    for name in parent_names:
        dag.add_node(name, noise_std=noise_std)
    dag.add_node(collider_name, noise_std=noise_std)

    for i, name in enumerate(parent_names):
        dag.add_edge(name, collider_name, weight=weights[i], transform=transforms[i])

    return dag


def create_mediator(
    treatment_name: str = "X",
    mediator_name: str = "M",
    outcome_name: str = "Y",
    direct_effect: float = 1.0,
    indirect_effect_xm: float = 1.0,
    indirect_effect_my: float = 1.0,
    transforms: dict[str, str | Transform] | None = None,
    noise_std: float = 1.0,
) -> DAG:
    """
    Create a mediation DAG: X -> M -> Y and X -> Y.

    Allows studying direct vs indirect effects.

    Parameters
    ----------
    treatment_name : str
        Name of treatment variable
    mediator_name : str
        Name of mediator variable
    outcome_name : str
        Name of outcome variable
    direct_effect : float
        Weight for X -> Y (direct path)
    indirect_effect_xm : float
        Weight for X -> M
    indirect_effect_my : float
        Weight for M -> Y
    transforms : dict[str, str | Transform] | None
        Dict of transforms for each edge
    noise_std : float
        Noise standard deviation

    Returns
    -------
    DAG
        DAG with mediation structure
    """
    dag = DAG()
    transforms = transforms or {}

    dag.add_node(treatment_name, noise_std=noise_std)
    dag.add_node(mediator_name, noise_std=noise_std)
    dag.add_node(outcome_name, noise_std=noise_std)

    dag.add_edge(
        treatment_name,
        mediator_name,
        weight=indirect_effect_xm,
        transform=transforms.get("X->M", "linear"),
    )
    dag.add_edge(
        mediator_name,
        outcome_name,
        weight=indirect_effect_my,
        transform=transforms.get("M->Y", "linear"),
    )
    dag.add_edge(
        treatment_name,
        outcome_name,
        weight=direct_effect,
        transform=transforms.get("X->Y", "linear"),
    )

    return dag


def create_instrument(
    instrument_name: str = "Z",
    treatment_name: str = "X",
    outcome_name: str = "Y",
    confounder_name: str = "U",
    z_x_weight: float = 1.0,
    x_y_weight: float = 1.0,
    u_x_weight: float = 0.5,
    u_y_weight: float = 0.5,
    transforms: dict[str, str | Transform] | None = None,
    noise_std: float = 1.0,
) -> DAG:
    """
    Create an instrumental variable DAG: Z -> X -> Y with U -> X and U -> Y.

    Z is an instrument (affects Y only through X), U is a confounder.

    Parameters
    ----------
    instrument_name : str
        Name of instrument variable
    treatment_name : str
        Name of treatment variable
    outcome_name : str
        Name of outcome variable
    confounder_name : str
        Name of confounder variable
    z_x_weight : float
        Weight for Z -> X
    x_y_weight : float
        Weight for X -> Y (causal effect of interest)
    u_x_weight : float
        Weight for U -> X (confounding)
    u_y_weight : float
        Weight for U -> Y (confounding)
    transforms : dict[str, str | Transform] | None
        Dict of transforms for each edge
    noise_std : float
        Noise standard deviation

    Returns
    -------
    DAG
        DAG with instrumental variable structure
    """
    dag = DAG()
    transforms = transforms or {}

    dag.add_node(instrument_name, noise_std=noise_std)
    dag.add_node(confounder_name, noise_std=noise_std)
    dag.add_node(treatment_name, noise_std=noise_std)
    dag.add_node(outcome_name, noise_std=noise_std)

    dag.add_edge(
        instrument_name,
        treatment_name,
        weight=z_x_weight,
        transform=transforms.get("Z->X", "linear"),
    )
    dag.add_edge(treatment_name, outcome_name, weight=x_y_weight, transform=transforms.get("X->Y", "linear"))
    dag.add_edge(
        confounder_name,
        treatment_name,
        weight=u_x_weight,
        transform=transforms.get("U->X", "linear"),
    )
    dag.add_edge(confounder_name, outcome_name, weight=u_y_weight, transform=transforms.get("U->Y", "linear"))

    return dag
