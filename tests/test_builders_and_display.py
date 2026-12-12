"""Tests of DAG patterns, random builders and the text/plot views."""

from typing import Literal

import matplotlib
import matplotlib.pyplot as plt
import pytest

from datagenerator import (
    DAG,
    DataGenerator,
    create_chain,
    create_collider,
    create_fork,
    create_instrument,
    create_mediator,
    create_random_classification,
    create_random_dag,
)

matplotlib.use("Agg")


@pytest.mark.parametrize(
    ("dag", "expected_parents"),
    [
        (create_chain(3), {"X0": [], "X1": ["X0"], "X2": ["X1"]}),
        (create_fork(), {"Z": [], "X0": ["Z"], "X1": ["Z"]}),
        (create_collider(), {"X0": [], "X1": [], "Y": ["X0", "X1"]}),
        (create_mediator(), {"X": [], "M": ["X"], "Y": ["M", "X"]}),
        (create_instrument(), {"Z": [], "U": [], "X": ["Z", "U"], "Y": ["X", "U"]}),
    ],
)
def test_patterns_have_expected_structure(dag: DAG, expected_parents: dict[str, list[str]]) -> None:
    """Each pattern has the documented parents and can be sampled."""
    assert {name: sorted(dag.parents(name)) for name in dag.nodes} == {
        name: sorted(parents) for name, parents in expected_parents.items()
    }
    assert DataGenerator(dag, seed=0).sample(5).shape[0] == 5


def test_random_dag_is_reproducible() -> None:
    """The same seed gives the same random DAG, transforms included."""
    first = create_random_dag(6, 0.9, seed=1, use_transform=True).show_equations()
    second = create_random_dag(6, 0.9, seed=1, use_transform=True).show_equations()
    assert first == second


@pytest.mark.parametrize("mode", ["generative", "causal"])
def test_random_classification_is_reproducible(mode: Literal["generative", "causal"]) -> None:
    """The same seed gives the same data, in both modes."""
    first = create_random_classification(n_features=6, mode=mode, seed=3).sample(100)
    second = create_random_classification(n_features=6, mode=mode, seed=3).sample(100)
    assert first.equals(second)
    assert first.shape == (100, 7)


def build_mixed_dag() -> DAG:
    """Build a small DAG with continuous and categorical nodes and an intervention."""
    dag = DAG().add_node("X").add_categorical_node("T", ["0", "1"], [0.5, 0.5])
    dag.add_edge("X", "T", weights={"1": 1.0}).add_edge("T", "Y", weights={"1": 2.0})
    return dag.add_edge("X", "Y", weight=0.5, transform="quadratic")


def test_text_views() -> None:
    """describe, show_equations and to_ascii render terms and interventions."""
    dag = build_mixed_dag()
    equations = dag.show_equations()
    assert "Y = 2.00 * 1[T=1] + 0.50 * X^2" in equations
    assert "score_1 = -0.69 + X" in equations  # baseline log(0.5)
    assert "X --(0.50 * X^2)--> Y" in dag.to_ascii()
    dag.intervene("X", 1.0)
    assert "INTERVENED: 1.0" in dag.describe()
    assert "X = 1.0  [intervened]" in dag.show_equations()


def test_plot_returns_figure() -> None:
    """Plot draws every node, highlighted ones included."""
    figure, axes = build_mixed_dag().plot(highlight=["Y"])
    assert len(axes.patches) == 3
    plt.close(figure)
