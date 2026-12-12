"""Tests of ClassificationDataGenerator, built on the core DAG."""

from typing import Any, Literal

import numpy as np
import pytest

from datagenerator import ClassificationDataGenerator, FeatureSpec


def build_causal(**settings: Any) -> ClassificationDataGenerator:
    """Build a causal-mode generator with f0 -> f1 -> y."""
    specs = [FeatureSpec("f0"), FeatureSpec("f1", parents=["f0"], weight_to_y=1.0)]
    return ClassificationDataGenerator(mode="causal", feature_specs=specs, seed=0, **settings)


def test_generative_mode_balance_and_shift() -> None:
    """P(y=1) is the class balance; the feature mean shifts by the class location."""
    generator = ClassificationDataGenerator(
        class_balance=0.2, feature_specs=[FeatureSpec("f0", loc_by_class=(0.0, 2.0))], n_noise_features=2, seed=0
    )
    data = generator.sample(200_000)
    assert list(data.columns) == ["f0", "noise_0", "noise_1", "y"]
    assert data["y"].mean() == pytest.approx(0.2, abs=0.005)
    means = data.groupby("y")["f0"].mean()
    assert means[1] - means[0] == pytest.approx(2.0, abs=0.02)


@pytest.mark.parametrize("link_function", ["logistic", "probit"])
def test_causal_mode_calibrates_intercept(link_function: str) -> None:
    """Without an explicit intercept, causal mode reaches the target balance."""
    generator = build_causal(class_balance=0.1, link_function=link_function)
    assert isinstance(generator.intercept, float)
    assert generator.sample(100_000)["y"].mean() == pytest.approx(0.1, abs=0.01)


def test_explicit_intercept_is_used() -> None:
    """P(y=1) = mean sigmoid(b + f1), with the sign of b respected."""
    generator = build_causal(intercept=-1.0)
    data = generator.sample(200_000)
    expected = np.mean(1 / (1 + np.exp(-(-1.0 + data["f1"]))))
    assert data["y"].mean() == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize(
    ("link_function", "weight", "balance"), [("probit", 10.0, 0.9), ("logistic", 50.0, 0.1), ("logistic", 50.0, 0.99)]
)
def test_calibration_with_large_weights(
    link_function: Literal["logistic", "probit"], weight: float, balance: float
) -> None:
    """Large weights need large intercepts: calibration reaches the target without saturating."""
    generator = ClassificationDataGenerator(
        mode="causal",
        class_balance=balance,
        link_function=link_function,
        feature_specs=[FeatureSpec("f0", weight_to_y=weight)],
        seed=0,
    )
    assert generator.sample(100_000)["y"].mean() == pytest.approx(balance, abs=0.01)


def test_extreme_intercept_keeps_feature_effect() -> None:
    """With intercept 40, a unit with eta = -45 still has P(y=1) = sigmoid(-5), not 1."""
    generator = ClassificationDataGenerator(
        mode="causal", intercept=40.0, feature_specs=[FeatureSpec("f0", weight_to_y=1.0)], seed=0
    )
    data = generator.sample_interventional(100_000, {"f0": -45.0})
    assert data["y"].mean() == pytest.approx(1 / (1 + np.exp(5.0)), abs=0.002)


def test_intervention_on_label_accepts_integer_class() -> None:
    """do(y_clean=1) with an int sets the true class; features follow in generative mode."""
    generator = ClassificationDataGenerator(
        label_noise=0.2, feature_specs=[FeatureSpec("f0", loc_by_class=(0.0, 3.0))], seed=0
    )
    data = generator.sample_interventional(50_000, {generator.clean_label: 1})
    assert data["f0"].mean() == pytest.approx(3.0, abs=0.02)
    assert data["y"].mean() == pytest.approx(0.8, abs=0.01)


def test_reserved_feature_names_raise() -> None:
    """Features cannot be named like the target or the noise features."""
    with pytest.raises(ValueError, match="reserved"):
        ClassificationDataGenerator(feature_specs=[FeatureSpec("y")])
    with pytest.raises(ValueError, match="reserved"):
        ClassificationDataGenerator(feature_specs=[FeatureSpec("noise_0")], n_noise_features=1)


def test_feature_columns_follow_specification_order() -> None:
    """Columns are in specification order, not topological order."""
    specs = [FeatureSpec("a"), FeatureSpec("b", parents=["c"]), FeatureSpec("c")]
    assert ClassificationDataGenerator(feature_specs=specs, seed=0).feature_names == ["a", "b", "c"]


def test_intervention_propagates_to_descendants() -> None:
    """do(f0=2) with f0 -> f1 gives mean(f1) = 2 and raises P(y=1)."""
    generator = build_causal(intercept=0.0)
    data = generator.sample_interventional(100_000, {"f0": 2.0})
    assert np.allclose(data["f0"], 2.0)
    assert data["f1"].mean() == pytest.approx(2.0, abs=0.02)
    assert data["y"].mean() > 0.7


def test_counterfactual_features_are_aligned() -> None:
    """do(f0=2) changes f1 by exactly 2 - f0 for every unit."""
    worlds = build_causal(intercept=0.0).sample_counterfactuals(1_000, {"factual": {}, "do": {"f0": 2.0}})
    factual = worlds["factual"]
    np.testing.assert_allclose(worlds["do"]["f1"] - factual["f1"], 2.0 - factual["f0"])


def test_label_noise_flips_with_given_probability() -> None:
    """P(y != y_clean | y_clean) = e for both classes; observed balance is p(1 - e) + (1 - p) e."""
    generator = ClassificationDataGenerator(
        class_balance=0.3, label_noise=0.1, feature_specs=[FeatureSpec("f0", loc_by_class=(0.0, 1.0))], seed=0
    )
    assert generator.sample(200_000)["y"].mean() == pytest.approx(0.3 * 0.9 + 0.7 * 0.1, abs=0.005)
    both = generator.generator.sample(400_000)
    for clean_class in ("0", "1"):
        rows = both["y_clean"] == clean_class
        flipped = both["y"][rows].astype(str) != clean_class
        assert flipped.mean() == pytest.approx(0.1, abs=0.005)


def test_generate_batch_shapes() -> None:
    """generate_batch returns arrays (X, y)."""
    features, labels = build_causal(intercept=0.0).generate_batch(50)
    assert features.shape == (50, 2) and labels.shape == (50,)


@pytest.mark.parametrize(
    "settings",
    [{"mode": "other"}, {"class_balance": 1.0}, {"label_noise": 0.5}, {"link_function": "linear"}],
)
def test_invalid_settings_raise(settings: dict[str, Any]) -> None:
    """Unknown modes and links, and out-of-range balance or noise raise."""
    with pytest.raises(ValueError):
        ClassificationDataGenerator(feature_specs=[FeatureSpec("f0")], **settings)


def test_unknown_parent_raises() -> None:
    """A feature cannot depend on a feature that is not specified."""
    with pytest.raises(ValueError, match="unknown feature"):
        ClassificationDataGenerator(feature_specs=[FeatureSpec("f1", parents=["f0"])])


def test_describe_and_equations_mention_target() -> None:
    """Text views include the settings and the label's equation."""
    generator = build_causal(intercept=0.5, label_noise=0.1)
    assert "intercept: 0.5000" in generator.describe()
    assert "y_clean ~ Softmax" in generator.show_equations()
