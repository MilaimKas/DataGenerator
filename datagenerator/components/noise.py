"""Noise distribution generators for structural causal models."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def format_number(value: float) -> str:
    """Return a number with at most three significant digits (``0.35355`` -> ``0.354``, ``1.0`` -> ``1``)."""
    return f"{value:.3g}"


class NoiseGenerator:
    """Base class for noise generators."""

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        raise NotImplementedError

    def math_notation(self) -> str:
        """Return concise mathematical notation for this noise distribution."""
        return f"ε ~ {self.__class__.__name__}"


@dataclass
class GaussianNoise(NoiseGenerator):
    """Gaussian (normal) noise."""

    mean: float = 0.0
    std: float = 1.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        return rng.normal(self.mean, self.std, n)

    def math_notation(self) -> str:
        """Return concise mathematical notation for Gaussian noise."""
        return f"ε ~ Gaussian(μ={format_number(self.mean)}, σ={format_number(self.std)})"


@dataclass
class UniformNoise(NoiseGenerator):
    """Uniform noise."""

    low: float = -1.0
    high: float = 1.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        return rng.uniform(self.low, self.high, n)

    def math_notation(self) -> str:
        """Return concise mathematical notation for Uniform noise."""
        return f"ε ~ Uniform({format_number(self.low)}, {format_number(self.high)})"


@dataclass
class LaplacianNoise(NoiseGenerator):
    """Laplacian (double exponential) noise - heavier tails than Gaussian."""

    loc: float = 0.0
    scale: float = 1.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        return rng.laplace(self.loc, self.scale, n)

    def math_notation(self) -> str:
        """Return concise mathematical notation for Laplacian noise."""
        return f"ε ~ Laplace(μ={format_number(self.loc)}, b={format_number(self.scale)})"


@dataclass
class StudentTNoise(NoiseGenerator):
    """Student's t noise - controllable heavy tails."""

    df: float = 3.0  # degrees of freedom (lower = heavier tails)
    scale: float = 1.0

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        return rng.standard_t(self.df, n) * self.scale

    def math_notation(self) -> str:
        """Return concise mathematical notation for Student's t noise."""
        return f"ε ~ StudentT(df={format_number(self.df)}, scale={format_number(self.scale)})"


@dataclass
class MixtureNoise(NoiseGenerator):
    """Mixture of noise distributions."""

    components: list[NoiseGenerator] = field(default_factory=list)
    weights: list[float] | None = None

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n noise values using the provided random generator."""
        if not self.components:
            return np.zeros(n)
        weights = self.weights or [1.0 / len(self.components)] * len(self.components)
        weights = np.array(weights) / np.sum(weights)
        component_indices = rng.choice(len(self.components), size=n, p=weights)
        result = np.zeros(n)
        for index, component in enumerate(self.components):
            mask = component_indices == index
            if mask.sum() > 0:
                result[mask] = component.sample(mask.sum(), rng)
        return result

    def math_notation(self) -> str:
        """Return concise mathematical notation for Mixture noise."""
        if not self.components:
            return "ε = 0"  # sample() returns zeros for an empty mixture
        weights = self.weights or [1.0 / len(self.components)] * len(self.components)
        total = sum(weights)
        # "0.7·Gaussian(...)": each component prefixed by its normalised weight
        component_strings = [
            f"{format_number(weight / total)}·{component.math_notation().replace('ε ~ ', '')}"
            for weight, component in zip(weights, self.components, strict=True)
        ]
        return f"ε ~ Mixture({', '.join(component_strings)})"


def noise_from_std(noise_type: str, noise_std: float, noise_params: dict[str, float]) -> NoiseGenerator:
    """Build a noise generator whose standard deviation is ``noise_std``.

    Parameters
    ----------
    noise_type : {"gaussian", "uniform", "laplacian", "student_t"}
        Noise family.
    noise_std : float
        Target standard deviation.
    noise_params : dict
        Extra parameters: ``mean`` (Gaussian), ``loc`` (Laplace), ``df`` (Student-t),
        or both ``low`` and ``high`` (uniform, overriding ``noise_std``).

    Returns
    -------
    NoiseGenerator
        Generator with the requested standard deviation.

    Raises
    ------
    ValueError
        For a negative ``noise_std``, a spread given twice, half a uniform range,
        Student-t with ``df <= 2`` (infinite variance), or an unknown family.
    """
    if noise_std < 0:
        raise ValueError(f"noise_std must be non-negative, got {noise_std}")
    if {"std", "scale"} & set(noise_params):
        raise ValueError("Give the spread through noise_std, not as 'std'/'scale' in noise_params.")
    if noise_type == "gaussian":
        return GaussianNoise(std=noise_std, **noise_params)
    if noise_type == "uniform":
        if "low" in noise_params or "high" in noise_params:
            if not {"low", "high"} <= set(noise_params):
                raise ValueError("Uniform noise needs both 'low' and 'high' in noise_params, or neither.")
            return UniformNoise(**noise_params)
        half_width = noise_std * np.sqrt(3.0)  # Uniform(-a, a) has variance a^2 / 3
        return UniformNoise(low=-half_width, high=half_width)
    if noise_type == "laplacian":
        return LaplacianNoise(scale=noise_std / np.sqrt(2.0), **noise_params)  # variance 2 b^2
    if noise_type == "student_t":
        degrees_of_freedom = noise_params.get("df", StudentTNoise.df)
        if degrees_of_freedom <= 2:
            raise ValueError(
                f"Student-t noise with df={degrees_of_freedom} has no finite variance, so noise_std is "
                "undefined. Use df > 2, or pass noise=StudentTNoise(df=..., scale=...) directly."
            )
        # scale * t_df has variance scale^2 * df / (df - 2)
        scale = noise_std * np.sqrt((degrees_of_freedom - 2) / degrees_of_freedom)
        return StudentTNoise(scale=scale, **noise_params)
    raise ValueError(f"Unknown noise type: {noise_type}")
