"""Regression tests for ClassificationDataGenerator and random DAG patterns."""

import warnings

import numpy as np
import pytest

from datagenerator import ClassificationDataGenerator, FeatureSpec, create_random_dag


def test_causal_mode_calibrates_intercept() -> None:
    """Without an explicit intercept, causal mode reaches the target class balance."""
    generator = ClassificationDataGenerator(
        mode="causal", class_balance=0.1, feature_specs=[FeatureSpec("f0", weight_to_y=1.5)], seed=0
    )
    assert isinstance(generator.intercept, float)
    _, labels = generator.generate_batch(100_000)
    assert labels.mean() == pytest.approx(0.1, abs=0.01)


def test_classification_intervention_propagates_to_descendants() -> None:
    """do(f0=2) with f0 -> f1 (weight 1) gives mean(f1) = 2."""
    generator = ClassificationDataGenerator(
        mode="causal",
        intercept=0.0,
        seed=0,
        feature_specs=[
            FeatureSpec("f0"),
            FeatureSpec("f1", parents=["f0"], parent_weights=[1.0], weight_to_y=1.0),
        ],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = generator.sample_interventional(100_000, {"f0": 2.0}, return_dataframe=True)
    assert np.allclose(data["f0"], 2.0)
    assert data["f1"].mean() == pytest.approx(2.0, abs=0.02)
    assert not generator.dag.nodes["f0"].intervened


def test_label_noise_moves_balance_as_documented() -> None:
    """Observed balance is p(1 - e) + (1 - p)e."""
    generator = ClassificationDataGenerator(
        class_balance=0.1, label_noise=0.1, feature_specs=[FeatureSpec("f0")], seed=0
    )
    _, labels = generator.generate_batch(200_000)
    assert labels.mean() == pytest.approx(0.1 * 0.9 + 0.9 * 0.1, abs=0.005)


def test_random_dag_with_transforms_is_reproducible() -> None:
    """``create_random_dag`` with a seed gives the same DAG, transforms included."""
    first = create_random_dag(6, 0.9, seed=1, use_transform=True).show_equations()
    second = create_random_dag(6, 0.9, seed=1, use_transform=True).show_equations()
    assert first == second


def test_classification_intervention_keeps_noise_aligned() -> None:
    """do(f0=2) changes f1 by exactly 2 - f0 for every unit with the same random state."""
    generator = ClassificationDataGenerator(
        mode="causal",
        intercept=0.0,
        seed=0,
        feature_specs=[FeatureSpec("f0"), FeatureSpec("f1", parents=["f0"], weight_to_y=1.0)],
    )
    factual = generator.generate_batch(1_000, return_dataframe=True, random_state=11)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        intervened = generator.sample_interventional(1_000, {"f0": 2.0}, return_dataframe=True, random_state=11)
    np.testing.assert_allclose(intervened["f1"] - factual["f1"], 2.0 - factual["f0"])
