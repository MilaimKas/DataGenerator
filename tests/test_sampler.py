"""Tests of sampling: mechanisms, categoricals, interventions and counterfactuals."""

import numpy as np
import pytest

from datagenerator import (
    DAG,
    CustomTransform,
    DataGenerator,
    GaussianNoise,
    LaplacianNoise,
    MixtureNoise,
)


def build_treatment_dag() -> DAG:
    """Build Z -> T (binary, baseline prevalence 10%), T -> Y (effect 2), Z -> Y."""
    dag = DAG().add_node("Z").add_categorical_node("T", ["0", "1"], [0.9, 0.1]).add_node("Y")
    dag.add_edge("Z", "T", weights={"1": 1.0})
    dag.add_edge("T", "Y", weights={"1": 2.0})
    dag.add_edge("Z", "Y", weight=1.5)
    return dag


def test_sample_returns_one_column_per_node() -> None:
    """Columns are the nodes in topological order; categoricals carry their labels."""
    data = DataGenerator(build_treatment_dag(), seed=0).sample(10)
    assert list(data.columns) == ["Z", "T", "Y"]
    assert list(data["T"].cat.categories) == ["0", "1"]


def test_linear_effect_and_output_transform() -> None:
    """Y = tanh(2 X + noise) with tiny noise reproduces the equation."""
    dag = DAG().add_node("X").add_node("Y", noise_std=1e-9, output_transform="tanh").add_edge("X", "Y", weight=2.0)
    data = DataGenerator(dag, seed=0).sample(1_000)
    np.testing.assert_allclose(data["Y"], np.tanh(2.0 * data["X"]), atol=1e-6)


def test_root_categorical_follows_probabilities() -> None:
    """A root categorical is sampled with its probabilities; p = 0 never occurs."""
    dag = DAG().add_categorical_node("C", ["a", "b", "c"], [0.3, 0.7, 0.0])
    shares = DataGenerator(dag, seed=0).sample(200_000)["C"].value_counts(normalize=True)
    assert shares["a"] == pytest.approx(0.3, abs=0.005)
    assert shares["c"] == 0.0


def test_child_categorical_uses_probabilities_as_baseline() -> None:
    """P(T=1 | Z) = sigmoid(logit(0.1) + Z): probabilities are per-category intercepts."""
    data = DataGenerator(build_treatment_dag(), seed=0).sample(400_000)
    expected = np.mean(1.0 / (1.0 + np.exp(-(np.log(0.1 / 0.9) + data["Z"]))))
    assert np.mean(data["T"] == "1") == pytest.approx(expected, abs=0.005)


def test_categorical_to_categorical_edge() -> None:
    """P(B=x | A) follows the weight table through the softmax."""
    dag = DAG().add_categorical_node("A", ["a0", "a1"], [0.5, 0.5]).add_categorical_node("B", ["x", "y"], [0.5, 0.5])
    dag.add_edge("A", "B", weights={"a1": {"x": 2.0}})
    data = DataGenerator(dag, seed=0).sample(200_000)
    share_x = data.groupby("A", observed=True)["B"].apply(lambda column: np.mean(column == "x"))
    assert share_x["a0"] == pytest.approx(0.5, abs=0.01)
    assert share_x["a1"] == pytest.approx(np.exp(2) / (1 + np.exp(2)), abs=0.01)


def test_probit_link() -> None:
    """With the probit link, P(T=1 | Z) = Phi(Phi^-1(0.3) + 0.5 Z)."""
    from scipy.stats import norm

    dag = DAG().add_node("Z").add_categorical_node("T", ["0", "1"], [0.7, 0.3], link="probit")
    dag.add_edge("Z", "T", weights={"1": 0.5})
    data = DataGenerator(dag, seed=0).sample(200_000)
    expected = np.mean(norm.cdf(norm.ppf(0.3) + 0.5 * data["Z"]))
    assert np.mean(data["T"] == "1") == pytest.approx(expected, abs=0.005)


def test_probit_needs_two_categories() -> None:
    """The probit link is binary only."""
    with pytest.raises(ValueError, match="two categories"):
        DAG().add_categorical_node("C", ["a", "b", "c"], [0.2, 0.3, 0.5], link="probit")


def test_nan_scores_raise() -> None:
    """0 * inf in a categorical score raises instead of picking a category silently."""
    overflowing = CustomTransform(func=lambda x: np.full_like(x, np.inf), name="overflow")
    dag = DAG().add_node("X").add_categorical_node("C", ["a", "b"])
    dag.add_edge("X", "C", weights={"a": 0.0}, transforms={"a": overflowing})
    with pytest.raises(ValueError, match="NaN"), np.errstate(invalid="ignore"):
        DataGenerator(dag, seed=0).sample(10)


def test_nan_after_baseline_raises() -> None:
    """A -inf baseline (p = 0) plus an infinite term is NaN and raises."""
    overflowing = CustomTransform(func=lambda x: np.full_like(x, np.inf), name="overflow")
    dag = DAG().add_node("X").add_categorical_node("C", ["a", "b"], [0.0, 1.0])
    dag.add_edge("X", "C", weights={"a": 1.0}, transforms={"a": overflowing})
    with pytest.raises(ValueError, match="NaN"), np.errstate(invalid="ignore"):
        DataGenerator(dag, seed=0).sample(10)


def test_probit_counterfactuals_are_monotone() -> None:
    """Raising the score of T=1 never turns a treated unit untreated."""
    dag = DAG().add_node("Z").add_categorical_node("T", ["0", "1"], [0.5, 0.5], link="probit")
    dag.add_edge("Z", "T", weights={"1": 1.0})
    worlds = DataGenerator(dag, seed=0).sample_counterfactuals(20_000, {"low": {"Z": 0.0}, "high": {"Z": 1.0}})
    treated_low = worlds["low"]["T"] == "1"
    assert (worlds["high"]["T"][treated_low] == "1").all()
    assert (worlds["high"]["T"] == "1").mean() > treated_low.mean()


def test_root_categorical_without_probabilities_raises() -> None:
    """A categorical without parents needs probabilities."""
    with pytest.raises(ValueError, match="probabilities"):
        DataGenerator(DAG().add_categorical_node("C", ["a", "b"]), seed=0).sample(5)


def test_intervention_propagates_and_is_temporary() -> None:
    """do(X=2) with X -> Y gives mean(Y) = 2 and leaves the DAG unchanged."""
    dag = DAG().add_edge("X", "Y")
    data = DataGenerator(dag, seed=0).sample_interventional(100_000, {"X": 2.0})
    assert data["Y"].mean() == pytest.approx(2.0, abs=0.02)
    assert dag.nodes["X"].intervention is None


def test_failed_interventional_call_changes_nothing() -> None:
    """An unknown node in the interventions must not leak earlier interventions."""
    dag = DAG().add_edge("X", "Y")
    with pytest.raises(ValueError, match="not in DAG"):
        DataGenerator(dag, seed=0).sample_interventional(5, {"X": 9.0, "typo": 1.0})
    assert dag.nodes["X"].intervention is None


def test_counterfactuals_give_exact_individual_effects() -> None:
    """With shared noise, Y(T=1) - Y(T=0) equals the effect 2 for every unit."""
    worlds = DataGenerator(build_treatment_dag(), seed=7).sample_counterfactuals(
        10_000, {"treated": {"T": "1"}, "control": {"T": "0"}}
    )
    np.testing.assert_allclose(worlds["treated"]["Y"] - worlds["control"]["Y"], 2.0)


def test_continuous_intervention_keeps_downstream_noise_aligned() -> None:
    """do(Z=0) changes Z only: Y's noise (a mixture) equals the factual one."""
    dag = DAG().add_node("Z").add_node("Y", noise=MixtureNoise([GaussianNoise(std=1.0), LaplacianNoise(scale=3.0)]))
    dag.add_edge("Z", "Y", weight=1.5)
    worlds = DataGenerator(dag, seed=5).sample_counterfactuals(5_000, {"factual": {}, "do": {"Z": 0.0}})
    np.testing.assert_allclose(worlds["do"]["Y"], worlds["factual"]["Y"] - 1.5 * worlds["factual"]["Z"])


def test_categorical_counterfactuals_are_stable() -> None:
    """Raising only the score of "a" moves units into "a", never between "b" and "c"."""
    dag = DAG().add_node("X").add_categorical_node("C", ["a", "b", "c"], [0.2, 0.4, 0.4])
    dag.add_edge("X", "C", weights={"a": 1.0})
    worlds = DataGenerator(dag, seed=0).sample_counterfactuals(20_000, {"low": {"X": 0.0}, "high": {"X": 2.0}})
    changed = worlds["low"]["C"] != worlds["high"]["C"]
    assert changed.any()
    assert (worlds["high"]["C"][changed] == "a").all()


def test_categorical_counterfactuals_do_not_depend_on_category_order() -> None:
    """The share of units switching to "a" is the same whatever the category order."""
    expected = 2 / 3 - 2 / (2 + np.exp(2.0))  # P(C != a | X=0) - P(C != a | X=2)
    for categories in (["a", "b", "c"], ["c", "b", "a"]):
        dag = DAG().add_node("X").add_categorical_node("C", categories)
        dag.add_edge("X", "C", weights={"a": 1.0})
        worlds = DataGenerator(dag, seed=0).sample_counterfactuals(50_000, {"low": {"X": 0.0}, "high": {"X": 2.0}})
        switched = np.mean(worlds["low"]["C"].astype(str) != worlds["high"]["C"].astype(str))
        assert switched == pytest.approx(expected, abs=0.01)


def test_same_seed_reproduces_sample() -> None:
    """Two generators with the same seed give identical data."""
    first = DataGenerator(build_treatment_dag(), seed=1).sample(100)
    second = DataGenerator(build_treatment_dag(), seed=1).sample(100)
    assert first.equals(second)
