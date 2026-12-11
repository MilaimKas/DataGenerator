"""Regression tests for DAG construction: noise scaling and edge validation."""

import numpy as np
import pytest

from datagenerator import DAG, DataGenerator


@pytest.mark.parametrize("noise_type", ["gaussian", "uniform", "laplacian", "student_t"])
@pytest.mark.parametrize("noise_std", [0.5, 3.0])
def test_noise_std_is_the_standard_deviation(noise_type: str, noise_std: float) -> None:
    """``noise_std`` gives the realised standard deviation for every noise type."""
    noise_params = {"df": 10} if noise_type == "student_t" else None
    dag = DAG().add_node("X", noise_type=noise_type, noise_std=noise_std, noise_params=noise_params)
    sample = DataGenerator(dag, seed=0).sample(400_000)
    assert sample.std() == pytest.approx(noise_std, rel=0.02)


def test_student_t_without_finite_variance_is_rejected() -> None:
    """Student-t with df <= 2 has no standard deviation to match."""
    with pytest.raises(ValueError, match="df"):
        DAG().add_node("X", noise_type="student_t", noise_params={"df": 2})


def test_uniform_explicit_bounds_override_noise_std() -> None:
    """Explicit low/high for uniform noise are kept as given."""
    dag = DAG().add_node("X", noise_type="uniform", noise_params={"low": 0.0, "high": 2.0})
    sample = DataGenerator(dag, seed=0).sample(10_000)
    assert sample.min() >= 0.0 and sample.max() <= 2.0


def test_duplicate_continuous_edge_raises() -> None:
    """Adding X -> Y twice is an error, not a silent sum of the two effects."""
    dag = DAG().add_edge("X", "Y", weight=1.0)
    with pytest.raises(ValueError, match="already exists"):
        dag.add_edge("X", "Y", weight=1.0)
    assert len(dag.edges["Y"]) == 1


def test_duplicate_categorical_edge_raises() -> None:
    """Adding the same categorical edge twice is an error."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y")
    dag.add_edge("T", "Y", weights={"1": 1.0})
    with pytest.raises(ValueError, match="already exists"):
        dag.add_edge("T", "Y", weights={"1": 1.0})


def test_scalar_weight_on_categorical_edge_raises() -> None:
    """A scalar ``weight`` cannot be silently dropped on a categorical edge."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y")
    with pytest.raises(ValueError, match="weights"):
        dag.add_edge("T", "Y", weight=2.0)


def test_categorical_edge_without_weights_raises() -> None:
    """A categorical edge without weights would have no effect at all."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y")
    with pytest.raises(ValueError, match="weights"):
        dag.add_edge("T", "Y")


def test_unknown_category_key_raises() -> None:
    """A misspelled category in ``weights`` raises instead of being ignored."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y")
    with pytest.raises(ValueError, match="Unknown categories"):
        dag.add_edge("T", "Y", weights={"one": 2.0})


def test_categorical_weights_on_continuous_edge_raise() -> None:
    """``weights`` on a continuous edge would be ignored, so it raises."""
    with pytest.raises(ValueError, match="categorical"):
        DAG().add_edge("X", "Y", weights={"a": 1.0})


def test_rejected_continuous_edge_leaves_dag_usable() -> None:
    """A cycle-creating continuous edge is fully rolled back."""
    dag = DAG().add_edge("X", "Y")
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("Y", "X")
    assert dag.nodes["X"].is_root
    assert DataGenerator(dag, seed=0).sample(5).shape == (5, 2)


def test_rejected_categorical_edge_leaves_dag_usable() -> None:
    """A cycle-creating categorical edge is fully rolled back."""
    dag = DAG().add_node("X").add_categorical_node("T", ["0", "1"])
    dag.add_edge("X", "T", weights={"1": 1.0})
    dag.add_edge("T", "Y", weights={"1": 1.0})
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("T", "X", weights={"1": 1.0})
    assert DataGenerator(dag, seed=0).to_dataframe(5).shape == (5, 3)


def test_categorical_edge_effect_matches_weight() -> None:
    """A categorical parent shifts the child by the weight of the active category."""
    dag = DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("Y", noise_std=0.1)
    dag.add_edge("T", "Y", weights={"1": 2.0})
    data = DataGenerator(dag, seed=0).to_dataframe(20_000)
    treated = data["T"] == "1"
    assert np.mean(data["Y"][treated]) - np.mean(data["Y"][~treated]) == pytest.approx(2.0, abs=0.01)


@pytest.mark.parametrize(
    ("noise_type", "noise_params"),
    [("gaussian", {"std": 2.0}), ("laplacian", {"scale": 2.0}), ("uniform", {"low": 0.0})],
)
def test_conflicting_noise_params_raise(noise_type: str, noise_params: dict[str, float]) -> None:
    """Spread given twice, or half a uniform range, raises a clear error."""
    with pytest.raises(ValueError):
        DAG().add_node("X", noise_type=noise_type, noise_params=noise_params)


def test_self_loop_is_rejected_without_side_effects() -> None:
    """A self-loop raises before creating any node."""
    dag = DAG()
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("X", "X")
    assert "X" not in dag.nodes
