"""Non-linear transformations for causal edge relationships."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

# list of available transform functions
transforms_available: tuple[str, ...] = (
    "linear",
    "identity",
    "quadratic",
    "cubic",
    "polynomial",
    "sigmoid",
    "tanh",
    "sin",
    "sinusoidal",
    "exp",
    "exponential",
    "log",
    "relu",
    "leaky_relu",
    "threshold",
    "step",
)


class Transform:
    """Base class for transformations applied to parent contributions."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x. Must be overridden by subclasses."""
        raise NotImplementedError

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        return f"{self.__class__.__name__}({var})"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}()"


@dataclass
class IdentityTransform(Transform):
    """No transformation (linear)."""

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return x

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        return var


@dataclass
class PolynomialTransform(Transform):
    """Polynomial transformation: sum of x^k for k in degrees."""

    degrees: list[int] = field(default_factory=lambda: [1])
    coefficients: list[float] | None = None

    def __post_init__(self) -> None:
        """Check that coefficients, if given, match the degrees."""
        if self.coefficients is not None and len(self.coefficients) != len(self.degrees):
            raise ValueError(f"Got {len(self.coefficients)} coefficients for {len(self.degrees)} degrees.")

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        coefficients = self.coefficients or [1.0] * len(self.degrees)
        result = np.zeros_like(x, dtype=float)
        for degree, coefficient in zip(self.degrees, coefficients, strict=True):
            result += coefficient * np.power(x, degree)
        return result

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        coefficients = self.coefficients or [1.0] * len(self.degrees)
        terms = []
        for degree, coefficient in zip(self.degrees, coefficients, strict=True):
            if degree == 1 and coefficient == 1.0:
                terms.append(var)
            elif degree == 1:
                terms.append(f"{coefficient:.2f} * {var}")
            elif coefficient == 1.0:
                terms.append(f"{var}^{degree}")
            else:
                terms.append(f"{coefficient:.2f} * {var}^{degree}")
        if len(terms) == 1:
            return terms[0]
        return "(" + " + ".join(terms) + ")"

    def __repr__(self) -> str:
        """Return string representation of the transform."""
        return f"PolynomialTransform(degrees={self.degrees})"


@dataclass
class SigmoidTransform(Transform):
    """Sigmoid transformation: 1 / (1 + exp(-scale * x))."""

    scale: float = 1.0
    shift: float = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return 1.0 / (1.0 + np.exp(-self.scale * (x - self.shift)))

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        if self.scale == 1.0 and self.shift == 0.0:
            return f"sigmoid({var})"
        elif self.shift == 0.0:
            return f"sigmoid({self.scale:.2f} * {var})"
        else:
            return f"sigmoid({self.scale:.2f} * ({var} - {self.shift:.2f}))"

    def __repr__(self) -> str:
        """Return string representation of the transform."""
        return f"SigmoidTransform(scale={self.scale})"


@dataclass
class TanhTransform(Transform):
    """Hyperbolic tangent transformation."""

    scale: float = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return np.tanh(self.scale * x)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        if self.scale == 1.0:
            return f"tanh({var})"
        return f"tanh({self.scale:.2f} * {var})"

    def __repr__(self) -> str:
        """Return string representation of the transform."""
        return f"TanhTransform(scale={self.scale})"


@dataclass
class SinusoidalTransform(Transform):
    """Sinusoidal transformation: amplitude * sin(frequency * x + phase)."""

    amplitude: float = 1.0
    frequency: float = 1.0
    phase: float = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return self.amplitude * np.sin(self.frequency * x + self.phase)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        # Build inner: frequency * var + phase
        inner = var if self.frequency == 1.0 else f"{self.frequency:.2f} * {var}"
        if self.phase != 0.0:
            inner = f"{inner} + {self.phase:.2f}"
        # Build outer: amplitude * sin(inner)
        if self.amplitude == 1.0:
            return f"sin({inner})"
        return f"{self.amplitude:.2f} * sin({inner})"

    def __repr__(self) -> str:
        """Return string representation of the transform."""
        return f"SinusoidalTransform(freq={self.frequency})"


@dataclass
class ExponentialTransform(Transform):
    """Exponential transformation: scale * exp(rate * x)."""

    scale: float = 1.0
    rate: float = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        # Clip to avoid overflow
        clipped = np.clip(self.rate * x, -50, 50)
        return self.scale * np.exp(clipped)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        inner = var if self.rate == 1.0 else f"{self.rate:.2f} * {var}"
        if self.scale == 1.0:
            return f"exp({inner})"
        return f"{self.scale:.2f} * exp({inner})"

    def __repr__(self) -> str:
        """Return string representation of the transform."""
        return f"ExponentialTransform(rate={self.rate})"


@dataclass
class LogTransform(Transform):
    """Log transformation: scale * log(|x| + epsilon)."""

    scale: float = 1.0
    epsilon: float = 1e-6

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return self.scale * np.log(np.abs(x) + self.epsilon)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        if self.scale == 1.0:
            return f"log(|{var}|)"
        return f"{self.scale:.2f} * log(|{var}|)"

    def __repr__(self) -> str:
        return f"LogTransform(scale={self.scale})"


@dataclass
class ReLUTransform(Transform):
    """ReLU transformation: max(0, x) or leaky variant."""

    negative_slope: float = 0.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return np.where(x > 0, x, self.negative_slope * x)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        if self.negative_slope == 0.0:
            return f"max(0, {var})"
        return f"leaky_relu({var}, α={self.negative_slope:.2f})"

    def __repr__(self) -> str:
        return f"ReLUTransform(negative_slope={self.negative_slope})"


@dataclass
class ThresholdTransform(Transform):
    """Threshold/step transformation."""

    threshold: float = 0.0
    below_value: float = 0.0
    above_value: float = 1.0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return np.where(x > self.threshold, self.above_value, self.below_value)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        return f"I({var} > {self.threshold:.2f})"

    def __repr__(self) -> str:
        return f"ThresholdTransform(threshold={self.threshold})"


@dataclass
class CompositeTransform(Transform):
    """Compose multiple transformations: t_n(...t_2(t_1(x)))."""

    transforms: list[Transform] = field(default_factory=list)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        result = x
        for transform in self.transforms:
            result = transform(result)
        return result

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        result = var
        for transform in self.transforms:
            result = transform.math_notation(result)
        return result

    def __repr__(self) -> str:
        return f"CompositeTransform({self.transforms})"


@dataclass
class CustomTransform(Transform):
    """Custom transformation using a user-provided function."""

    func: Callable[[np.ndarray], np.ndarray] = field(default=lambda x: x)
    name: str = "custom"

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Apply the transformation to input array x."""
        return self.func(x)

    def math_notation(self, var: str) -> str:
        """Return mathematical notation for this transform applied to var."""
        return f"{self.name}({var})"

    def __repr__(self) -> str:
        return f"CustomTransform({self.name})"


def get_transform(name: str, **kwargs: Any) -> Transform:
    """Return a transform by name.

    Parameters
    ----------
    name : str
        One of ``transforms_available`` (e.g. "quadratic", "tanh", "exp").
    **kwargs
        Parameters passed to the transform's constructor (where it takes any).

    Returns
    -------
    Transform
        The transform instance.
    """
    factories: dict[str, Callable[[], Transform]] = {
        "linear": lambda: IdentityTransform(),
        "identity": lambda: IdentityTransform(),
        "quadratic": lambda: PolynomialTransform(degrees=[2]),
        "cubic": lambda: PolynomialTransform(degrees=[3]),
        "polynomial": lambda: PolynomialTransform(**kwargs),
        "sigmoid": lambda: SigmoidTransform(**kwargs),
        "tanh": lambda: TanhTransform(**kwargs),
        "sin": lambda: SinusoidalTransform(**kwargs),
        "sinusoidal": lambda: SinusoidalTransform(**kwargs),
        "exp": lambda: ExponentialTransform(**kwargs),
        "exponential": lambda: ExponentialTransform(**kwargs),
        "log": lambda: LogTransform(**kwargs),
        "relu": lambda: ReLUTransform(**kwargs),
        "leaky_relu": lambda: ReLUTransform(negative_slope=0.1, **kwargs),
        "threshold": lambda: ThresholdTransform(**kwargs),
        "step": lambda: ThresholdTransform(**kwargs),
    }
    if name not in factories:
        raise ValueError(f"Unknown transform: {name}. Available: {list(factories.keys())}")
    if kwargs and name in ("linear", "identity", "quadratic", "cubic"):
        raise ValueError(f"Transform '{name}' takes no parameters; use 'polynomial' with degrees/coefficients.")
    return factories[name]()
