"""Regression tests for DataGenerator: categoricals, interventions, counterfactuals."""

import numpy as np
import pytest

from datagenerator import DAG, CustomTransform, DataGenerator, GaussianNoise, LaplacianNoise, MixtureNoise


def build_treatment_dag() -> DAG:
    """Build Z -> T (binary, baseline prevalence 10%), T -> Y, Z -> Y."""
    dag = DAG().add_node("Z").add_categorical_node("T", ["0", "1"], [0.9, 0.1]).add_node("Y")
    dag.add_edge("Z", "T", weights={"1": 1.0})
    dag.add_edge("T", "Y", weights={"1": 2.0})
    dag.add_edge("Z", "Y", weight=1.5)
    return dag


def test_root_categorical_follows_probabilities() -> None:
    """A root categorical is sampled with its given probabilities."""
    dag = DAG().add_categorical_node("C", ["a", "b", "c"], [0.2, 0.3, 0.5])
    shares = DataGenerator(dag, seed=0).to_dataframe(200_000)["C"].value_counts(normalize=True)
    assert shares["a"] == pytest.approx(0.2, abs=0.005)
    assert shares["c"] == pytest.approx(0.5, abs=0.005)


def test_child_categorical_uses_probabilities_as_baseline() -> None:
    """P(T=1 | Z) = sigmoid(logit(0.1) + Z): probabilities are per-category intercepts."""
    data = DataGenerator(build_treatment_dag(), seed=0).to_dataframe(400_000)
    expected = np.mean(1.0 / (1.0 + np.exp(-(np.log(0.1 / 0.9) + data["Z"]))))
    assert np.mean(data["T"] == "1") == pytest.approx(expected, abs=0.005)
    # Near Z = 0 the share is the baseline 10%
    near_zero = np.abs(data["Z"]) < 0.05
    assert np.mean(data["T"][near_zero] == "1") == pytest.approx(0.1, abs=0.02)


def test_column_names_match_sample_columns() -> None:
    """``get_column_names`` describes the columns of ``sample``, one-hot included."""
    dag = DAG().add_categorical_node("C", ["a", "b", "c"], [0.2, 0.3, 0.5]).add_node("Y")
    dag.add_edge("C", "Y", weights={"b": 1.0, "c": 2.0})
    generator = DataGenerator(dag, seed=0)
    names = generator.get_column_names()
    array = generator.sample(5)
    assert array.shape[1] == len(names)
    assert set(names) == {"C_a", "C_b", "C_c", "Y"}


def test_failed_interventional_call_leaves_dag_unchanged() -> None:
    """An unknown node in the interventions must not leak earlier interventions."""
    dag = DAG().add_edge("X", "Y")
    generator = DataGenerator(dag, seed=0)
    with pytest.raises(ValueError, match="not in DAG"):
        generator.sample_interventional(5, {"X": 9.0, "typo": 1.0})
    assert not dag.nodes["X"].intervened
    assert not np.allclose(generator.sample(5, return_dict=True)["X"], 9.0)


def test_interventional_restores_state_after_success() -> None:
    """Temporary interventions are removed after sampling."""
    dag = build_treatment_dag()
    generator = DataGenerator(dag, seed=0)
    generator.sample_interventional(5, {"T": "1", "Z": 0.0})
    assert not any(node.intervened for node in dag.nodes.values())


def test_intervention_propagates_to_descendants() -> None:
    """do(X=2) with X -> Y (weight 1) gives mean(Y) = 2."""
    dag = DAG().add_edge("X", "Y")
    data = DataGenerator(dag, seed=0).sample_interventional(100_000, {"X": 2.0}, return_dict=True)
    assert data["Y"].mean() == pytest.approx(2.0, abs=0.02)


def test_counterfactuals_give_exact_individual_effects() -> None:
    """With shared noise, Y(T=1) - Y(T=0) is exactly the effect 2 for every unit."""
    worlds = DataGenerator(build_treatment_dag(), seed=7).sample_counterfactuals(
        10_000, {"treated": {"T": "1"}, "control": {"T": "0"}}
    )
    individual_effects = worlds["treated"]["Y"] - worlds["control"]["Y"]
    np.testing.assert_allclose(individual_effects, 2.0)


def test_counterfactuals_share_noise_with_factual_world() -> None:
    """Units treated in the factual world have the same Y as in the do(T=1) world."""
    worlds = DataGenerator(build_treatment_dag(), seed=3).sample_counterfactuals(
        10_000, {"factual": {}, "treated": {"T": "1"}}
    )
    factual, treated = worlds["factual"], worlds["treated"]
    np.testing.assert_allclose(factual["Z"], treated["Z"])
    is_treated = factual["T"] == "1"
    np.testing.assert_allclose(factual["Y"][is_treated], treated["Y"][is_treated])


def test_same_seed_reproduces_sample() -> None:
    """Two generators with the same seed give identical data."""
    first = DataGenerator(build_treatment_dag(), seed=1).to_dataframe(100)
    second = DataGenerator(build_treatment_dag(), seed=1).to_dataframe(100)
    assert first.equals(second)


def test_continuous_intervention_keeps_downstream_noise_aligned() -> None:
    """do(Z=0) changes Z only: Y's noise (mixture included) is identical to the factual world."""
    dag = DAG().add_node("Z").add_node("Y", noise=MixtureNoise([GaussianNoise(std=1.0), LaplacianNoise(scale=3.0)]))
    dag.add_edge("Z", "Y", weight=1.5)
    worlds = DataGenerator(dag, seed=5).sample_counterfactuals(5_000, {"factual": {}, "do": {"Z": 0.0}})
    factual_noise = worlds["factual"]["Y"] - 1.5 * worlds["factual"]["Z"]
    np.testing.assert_allclose(worlds["do"]["Y"], factual_noise)


def build_categorical_outcome_dag(categories: list[str]) -> DAG:
    """Build X -> C (three categories) where X raises only the score of category "a"."""
    dag = DAG().add_node("X").add_categorical_node("C", categories, [0.2, 0.4, 0.4])
    dag.add_edge("X", "C", weights={"a": 1.0})
    return dag


def test_categorical_counterfactuals_are_stable() -> None:
    """Raising only the score of "a" moves units into "a" and never between "b" and "c"."""
    worlds = DataGenerator(build_categorical_outcome_dag(["a", "b", "c"]), seed=0).sample_counterfactuals(
        20_000, {"low": {"X": 0.0}, "high": {"X": 2.0}}
    )
    low, high = worlds["low"]["C"].astype(str), worlds["high"]["C"].astype(str)
    changed = low != high
    assert changed.any()
    assert (high[changed] == "a").all()


def test_categorical_counterfactuals_do_not_depend_on_category_order() -> None:
    """The share of units switching to "a" is the same whatever the order of categories."""
    switch_shares = []
    for categories in (["a", "b", "c"], ["c", "b", "a"]):
        dag = DAG().add_node("X").add_categorical_node("C", categories, None)
        dag.add_edge("X", "C", weights={"a": 1.0})
        worlds = DataGenerator(dag, seed=0).sample_counterfactuals(50_000, {"low": {"X": 0.0}, "high": {"X": 2.0}})
        switch_shares.append(np.mean(worlds["low"]["C"].astype(str) != worlds["high"]["C"].astype(str)))
    # Exact value: P(C != a | X=0) - P(C != a | X=2) = 2/3 - 2/(2 + e^2)
    expected = 2 / 3 - 2 / (2 + np.exp(2.0))
    assert switch_shares == pytest.approx([expected, expected], abs=0.01)


def test_zero_probability_category_is_never_sampled() -> None:
    """A category with baseline probability 0 never appears."""
    dag = DAG().add_categorical_node("C", ["a", "b", "c"], [0.5, 0.5, 0.0])
    assert "c" not in set(DataGenerator(dag, seed=0).to_dataframe(50_000)["C"])


def test_sub_node_is_rejected_as_intervention_target() -> None:
    """Internal one-hot sub-nodes cannot be intervened on directly."""
    generator = DataGenerator(build_treatment_dag(), seed=0)
    with pytest.raises(ValueError, match="sub-node"):
        generator.sample_interventional(5, {"T_1": 1.0})


def test_sub_node_is_rejected_as_edge_endpoint() -> None:
    """Edges must target the categorical variable, not its sub-nodes."""
    with pytest.raises(ValueError, match="sub-node"):
        build_treatment_dag().add_edge("Z", "T_1", weight=3.0)


def test_name_collisions_are_rejected() -> None:
    """Categorical sub-node names may not collide with existing nodes, nor the reverse."""
    with pytest.raises(ValueError, match="collide"):
        DAG().add_node("T_1").add_categorical_node("T", ["0", "1"], [0.5, 0.5])
    with pytest.raises(ValueError, match="collide"):
        DAG().add_categorical_node("A", ["B_C", "x"], [0.5, 0.5]).add_categorical_node("A_B", ["C", "y"], [0.5, 0.5])
    with pytest.raises(ValueError, match="categorical"):
        DAG().add_categorical_node("T", ["0", "1"], [0.5, 0.5]).add_node("T")


def test_nan_scores_raise() -> None:
    """0 * inf in a categorical score raises instead of silently picking category 0."""
    overflowing = CustomTransform(func=lambda x: np.full_like(x, np.inf), name="overflow")
    dag = DAG().add_node("X").add_categorical_node("C", ["a", "b"], None)
    dag.add_edge("X", "C", weights={"a": 0.0}, transforms={"a": overflowing})
    with pytest.raises(ValueError, match="NaN"):
        DataGenerator(dag, seed=0).sample(10)
