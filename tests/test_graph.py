"""Tests of DAG construction: nodes, noise scaling, edge validation and rollback."""

from typing import Any

import numpy as np
import pytest

from datagenerator import DAG, DataGenerator


@pytest.mark.parametrize("noise_type", ["gaussian", "uniform", "laplacian", "student_t"])
@pytest.mark.parametrize("noise_std", [0.5, 3.0])
def test_noise_std_is_the_standard_deviation(noise_type: str, noise_std: float) -> None:
    """``noise_std`` gives the realised standard deviation for every noise type."""
    noise_params = {"df": 10.0} if noise_type == "student_t" else None
    dag = DAG().add_node("X", noise_type=noise_type, noise_std=noise_std, noise_params=noise_params)
    assert DataGenerator(dag, seed=0).sample(400_000)["X"].std() == pytest.approx(noise_std, rel=0.02)


@pytest.mark.parametrize(
    ("noise_type", "noise_params"),
    [("student_t", {"df": 2.0}), ("gaussian", {"std": 2.0}), ("laplacian", {"scale": 2.0}), ("uniform", {"low": 0.0})],
)
def test_invalid_noise_settings_raise(noise_type: str, noise_params: dict[str, float]) -> None:
    """Infinite variance, a spread given twice, or half a uniform range raise."""
    with pytest.raises(ValueError):
        DAG().add_node("X", noise_type=noise_type, noise_params=noise_params)


def test_duplicate_node_raises() -> None:
    """A node name can only be used once, continuous or categorical."""
    with pytest.raises(ValueError, match="already exists"):
        DAG().add_node("X").add_categorical_node("X", ["a", "b"], [0.5, 0.5])


def test_duplicate_edge_raises() -> None:
    """Adding X -> Y twice is an error, not a silent sum of two effects."""
    dag = DAG().add_edge("X", "Y")
    with pytest.raises(ValueError, match="already exists"):
        dag.add_edge("X", "Y")
    assert dag.parents("Y") == ["X"]


def test_self_loop_raises_without_side_effects() -> None:
    """A self-loop raises before creating any node."""
    dag = DAG()
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("X", "X")
    assert dag.nodes == {}


def test_cycle_is_rolled_back() -> None:
    """A cycle-creating edge leaves the DAG as it was, also for categoricals."""
    dag = DAG().add_node("X").add_categorical_node("T", ["0", "1"])
    dag.add_edge("X", "T", weights={"1": 1.0}).add_edge("T", "Y", weights={"1": 1.0})
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("Y", "X")
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("T", "X", weights={"1": 1.0})
    assert dag.parents("X") == []
    assert DataGenerator(dag, seed=0).sample(5).shape == (5, 3)


def test_invalid_edge_does_not_create_nodes() -> None:
    """Arguments are validated before any endpoint is auto-created."""
    dag = DAG().add_edge("A", "B")
    with pytest.raises(ValueError):
        dag.add_edge("New", "B", weights={"x": 1.0})
    assert set(dag.nodes) == {"A", "B"}


def test_cycle_rollback_for_categorical_targets() -> None:
    """Rejected continuous -> categorical and categorical -> categorical edges leave no terms."""
    dag = DAG().add_categorical_node("A", ["a0", "a1"], [0.5, 0.5]).add_categorical_node("B", ["b0", "b1"])
    dag.add_edge("A", "B", weights={"a1": {"b1": 1.0}}).add_edge("B", "X", weights={"b1": 1.0})
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("X", "A", weights={"a1": 1.0})
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("B", "A", weights={"b1": {"a1": 1.0}})
    assert dag.parents("A") == []


def test_duplicate_categorical_edges_raise() -> None:
    """Duplicates are rejected for every edge kind involving a categorical."""
    dag = DAG().add_categorical_node("A", ["a0", "a1"], [0.5, 0.5]).add_categorical_node("B", ["b0", "b1"])
    dag.add_edge("A", "B", weights={"a1": {"b1": 1.0}}).add_edge("A", "Y", weights={"a1": 1.0})
    dag.add_edge("Y", "B", weights={"b1": 1.0})
    for source, target, weights in [("A", "B", {"a0": {"b1": 1.0}}), ("A", "Y", {"a0": 1.0}), ("Y", "B", {"b0": 1.0})]:
        with pytest.raises(ValueError, match="already exists"):
            dag.add_edge(source, target, weights=weights)


def test_empty_weight_table_raises() -> None:
    """A categorical -> categorical edge without any weight would add no edge."""
    dag = DAG().add_categorical_node("A", ["a0", "a1"], [0.5, 0.5]).add_categorical_node("B", ["b0", "b1"])
    with pytest.raises(ValueError, match="at least one weight"):
        dag.add_edge("A", "B", weights={"a1": {}})


def test_categories_must_be_strings_and_accept_integer_lookup() -> None:
    """Non-string labels are refused; an integer intervention matches its string label."""
    with pytest.raises(TypeError, match="strings"):
        DAG().add_categorical_node("C", [0, 1], [0.5, 0.5])  # type: ignore[list-item]
    dag = DAG().add_categorical_node("C", ["0", "1"], [0.5, 0.5])
    assert (DataGenerator(dag, seed=0).sample_interventional(5, {"C": 1})["C"] == "1").all()
    with pytest.raises(ValueError, match="not a category"):
        dag.intervene("C", True)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_invalid_continuous_intervention_values(value: float) -> None:
    """NaN, infinity and booleans are not valid intervention values."""
    with pytest.raises((TypeError, ValueError)):
        DAG().add_node("X").intervene("X", value)


def test_direct_term_changes_are_seen_by_sampling() -> None:
    """The topological order is recomputed, so terms added directly are respected."""
    from datagenerator import ParentTerm

    dag = DAG().add_node("Y").add_node("X")
    dag.nodes["Y"].mechanism.add_term(ParentTerm("X", 2.0))
    assert dag.topological_order() == ["X", "Y"]


@pytest.mark.parametrize(
    ("edge_arguments", "message"),
    [
        ({"weight": 2.0}, "weights"),
        ({}, "weights"),
        ({"weights": {"one": 2.0}}, "Unknown categories"),
        ({"weights": {"1": 2.0}, "transforms": {"1": "tanh"}}, "transforms"),
    ],
)
def test_invalid_categorical_parent_edges_raise(edge_arguments: dict[str, Any], message: str) -> None:
    """Scalar weights, missing weights, unknown categories and transforms on indicators raise."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y")
    with pytest.raises(ValueError, match=message):
        dag.add_edge("T", "Y", **edge_arguments)


def test_categorical_weights_on_continuous_edge_raise() -> None:
    """``weights`` on a continuous edge would be ignored, so it raises."""
    with pytest.raises(ValueError, match="categorical"):
        DAG().add_edge("X", "Y", weights={"a": 1.0})


def test_parents_children_and_order() -> None:
    """Structure queries follow the terms of the mechanisms."""
    dag = DAG().add_edge("A", "B").add_edge("A", "C").add_edge("B", "C")
    assert dag.parents("C") == ["A", "B"]
    assert dag.children("A") == ["B", "C"]
    assert dag.topological_order() == ["A", "B", "C"]
    assert repr(dag) == "DAG(nodes=3, edges=3)"


def test_intervention_validation() -> None:
    """Interventions check the node and the type of value."""
    dag = DAG().add_node("X").add_categorical_node("T", ["0", "1"], [0.5, 0.5])
    with pytest.raises(ValueError, match="not in DAG"):
        dag.intervene("Z", 1.0)
    with pytest.raises(TypeError):
        dag.intervene("X", "high")
    with pytest.raises(ValueError, match="not a category"):
        dag.intervene("T", "2")
    dag.intervene("X", 1.0).intervene("T", "1")
    assert np.allclose(DataGenerator(dag, seed=0).sample(5)["X"], 1.0)
    dag.clear_interventions()
    assert all(node.intervention is None for node in dag.nodes.values())


def test_copy_is_independent() -> None:
    """A copied DAG does not share mechanisms with the original."""
    dag = DAG().add_edge("X", "Y")
    copied = dag.copy()
    copied.add_edge("Y", "Z")
    assert "Z" not in dag.nodes
