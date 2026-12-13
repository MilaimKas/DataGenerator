"""Tests of the transforms and noise components."""

import numpy as np
import pytest

from datagenerator import (
    CompositeTransform,
    CustomTransform,
    GaussianNoise,
    LaplacianNoise,
    MixtureNoise,
    PolynomialTransform,
    SigmoidTransform,
    StudentTNoise,
    get_transform,
)
from datagenerator.components.transforms import transforms_available

INPUTS = np.linspace(-3.0, 3.0, 13)


@pytest.mark.parametrize("name", transforms_available)
def test_every_named_transform_is_finite_and_has_notation(name: str) -> None:
    """Each transform name evaluates to finite values and renders its notation."""
    transform = get_transform(name)
    assert np.isfinite(transform(INPUTS)).all()
    assert "X" in transform.math_notation("X")
    assert repr(transform)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("quadratic", INPUTS**2),
        ("cubic", INPUTS**3),
        ("tanh", np.tanh(INPUTS)),
        ("sigmoid", 1 / (1 + np.exp(-INPUTS))),
        ("relu", np.maximum(INPUTS, 0)),
        ("leaky_relu", np.where(INPUTS > 0, INPUTS, 0.1 * INPUTS)),
        ("threshold", (INPUTS > 0).astype(float)),
        ("exp", np.exp(INPUTS)),
        ("sin", np.sin(INPUTS)),
    ],
)
def test_named_transform_values(name: str, expected: np.ndarray) -> None:
    """Named transforms compute their documented function."""
    np.testing.assert_allclose(get_transform(name)(INPUTS), expected)


def test_transform_parameters_and_composition() -> None:
    """Parameters reach the transform; composition applies inner first."""
    polynomial = PolynomialTransform(degrees=[1, 2], coefficients=[2.0, 0.5])
    np.testing.assert_allclose(polynomial(INPUTS), 2 * INPUTS + 0.5 * INPUTS**2)
    composite = CompositeTransform([PolynomialTransform(degrees=[2]), SigmoidTransform(scale=0.5)])
    np.testing.assert_allclose(composite(INPUTS), 1 / (1 + np.exp(-0.5 * INPUTS**2)))
    assert composite.math_notation("X") == "sigmoid(0.50 * X^2)"
    assert CustomTransform(func=np.abs, name="abs").math_notation("X") == "abs(X)"


def test_ignored_transform_arguments_raise() -> None:
    """Parameters for parameterless transforms and mismatched coefficients raise."""
    with pytest.raises(ValueError, match="no parameters"):
        get_transform("quadratic", scale=2.0)
    with pytest.raises(ValueError, match="coefficients"):
        PolynomialTransform(degrees=[1, 2], coefficients=[1.0])


def test_unknown_transform_name_raises() -> None:
    """An unknown name lists the available transforms."""
    with pytest.raises(ValueError, match="Available"):
        get_transform("square")


def test_mixture_noise_mixes_components() -> None:
    """A mixture of N(0, 1) and N(10, 1) with weights 0.7/0.3 has mean 3."""
    from datagenerator import GaussianNoise

    mixture = MixtureNoise([GaussianNoise(std=1.0), GaussianNoise(mean=10.0, std=1.0)], weights=[0.7, 0.3])
    assert mixture.sample(100_000, np.random.default_rng(0)).mean() == pytest.approx(3.0, abs=0.05)
    assert "Mixture" in mixture.math_notation()


def test_noise_notation_rounds_parameters() -> None:
    """Noise notation shows at most three significant digits and the mixture weights."""
    assert LaplacianNoise(scale=0.5 / np.sqrt(2)).math_notation() == "ε ~ Laplace(μ=0, b=0.354)"
    assert StudentTNoise(df=3, scale=1 / np.sqrt(3)).math_notation() == "ε ~ StudentT(df=3, scale=0.577)"
    mixture = MixtureNoise(components=[GaussianNoise(), LaplacianNoise(scale=2.0)], weights=[7, 3])
    assert mixture.math_notation() == "ε ~ Mixture(0.7·Gaussian(μ=0, σ=1), 0.3·Laplace(μ=0, b=2))"
    assert MixtureNoise().math_notation() == "ε = 0"
