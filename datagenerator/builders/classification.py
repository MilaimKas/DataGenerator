"""Binary classification data, built as a DAG with a target node ``y``.

Two modes:

- ``generative`` (y -> X): ``y`` is a root with ``P(y=1) = class_balance``; each
  feature is shifted by ``loc_by_class[y]``.
- ``causal`` (X -> y): ``y`` is a binary child of the features,
  ``P(y=1 | X) = link(intercept + sum_i weight_to_y_i * f_i(X_i))``, with the
  intercept calibrated to reach ``class_balance`` unless given.

Label noise is part of the model: the clean label ``y_clean`` causes the observed
``y`` through a categorical -> categorical edge that flips it with probability
``label_noise``. Everything is sampled by the core ``DataGenerator``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from datagenerator.components.noise import NoiseGenerator
from datagenerator.components.transforms import Transform
from datagenerator.core.graph import DAG
from datagenerator.core.mechanisms import CategoricalMechanism
from datagenerator.core.sampler import DataGenerator

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

TARGET = "y"
CLEAN_TARGET = "y_clean"
CALIBRATION_SAMPLES = 10_000


@dataclass
class FeatureSpec:
    """Specification of one informative feature.

    Attributes
    ----------
    name : str
        Feature name.
    loc_by_class : tuple of float
        Generative mode: feature shift for y=0 and y=1.
    weight_to_y : float
        Causal mode: weight of the feature in the linear predictor of y.
    transform_to_y : str or Transform or None
        Causal mode: transform of the feature before weighting.
    noise_std : float
        Standard deviation of the Gaussian noise (ignored if ``noise`` is given).
    noise : NoiseGenerator or None
        Custom noise distribution.
    parents : list of str
        Other features this feature depends on.
    parent_weights : list of float
        Weight of each parent (default 1.0).
    parent_transforms : list of str or Transform
        Transform of each parent (default linear).
    output_transform : str or Transform or None
        Function applied to the feature's total (terms + noise).
    """

    name: str
    loc_by_class: tuple[float, float] = (0.0, 0.0)
    weight_to_y: float = 0.0
    transform_to_y: str | Transform | None = None
    noise_std: float = 1.0
    noise: NoiseGenerator | None = None
    parents: list[str] = field(default_factory=list)
    parent_weights: list[float] = field(default_factory=list)
    parent_transforms: list[str | Transform] = field(default_factory=list)
    output_transform: str | Transform | None = None

    def __post_init__(self) -> None:
        """Fill default parent weights and transforms; check lengths."""
        default_transforms: list[str | Transform] = ["linear" for _ in self.parents]
        self.parent_weights = list(self.parent_weights) or [1.0] * len(self.parents)
        self.parent_transforms = list(self.parent_transforms) or default_transforms
        if not len(self.parents) == len(self.parent_weights) == len(self.parent_transforms):
            raise ValueError(f"Feature '{self.name}': parents, parent_weights and parent_transforms differ in length.")


class ClassificationDataGenerator:
    """Synthetic binary classification data from a structural causal model.

    Parameters
    ----------
    mode : {"generative", "causal"}
        ``generative``: y -> X; ``causal``: X -> y.
    class_balance : float
        Target ``P(y=1)`` of the clean label. Label noise e moves the observed
        share to ``class_balance * (1 - e) + (1 - class_balance) * e``.
    feature_specs : list of FeatureSpec
        Informative features.
    n_noise_features : int
        Number of independent Gaussian features without signal.
    noise_feature_std : float
        Standard deviation of the noise features.
    link_function : {"logistic", "probit"}
        Causal mode: link between the linear predictor and ``P(y=1)``.
    intercept : float, optional
        Causal mode: intercept of the linear predictor; calibrated if None.
    label_noise : float
        Probability of flipping the label, in [0, 0.5).
    seed : int, optional
        Random seed.

    Notes
    -----
    The DAG has a node ``y`` (observed label) and, when ``label_noise > 0``, a node
    ``y_clean`` (true label) causing it. To intervene on the class itself, use the
    node named by ``clean_label``, e.g. ``sample_interventional(n, {gen.clean_label: 1})``;
    intervening on ``y`` with label noise only sets the observed label. The names
    ``y``, ``y_clean`` and ``noise_<i>`` are reserved.
    """

    def __init__(
        self,
        mode: Literal["generative", "causal"] = "generative",
        class_balance: float = 0.5,
        feature_specs: list[FeatureSpec] | None = None,
        n_noise_features: int = 0,
        noise_feature_std: float = 1.0,
        link_function: Literal["logistic", "probit"] = "logistic",
        intercept: float | None = None,
        label_noise: float = 0.0,
        seed: int | None = None,
    ) -> None:
        """Validate the settings, build the DAG and calibrate the intercept."""
        if mode not in ("generative", "causal"):
            raise ValueError(f"Unknown mode '{mode}'. Use 'generative' or 'causal'.")
        if link_function not in ("logistic", "probit"):
            raise ValueError(f"Unknown link function '{link_function}'. Use 'logistic' or 'probit'.")
        if not 0.0 < class_balance < 1.0:
            raise ValueError(f"class_balance must be strictly between 0 and 1, got {class_balance}.")
        if not 0.0 <= label_noise < 0.5:
            raise ValueError(f"label_noise must be in [0, 0.5), got {label_noise}.")
        reserved = {TARGET, CLEAN_TARGET} | {f"noise_{i}" for i in range(n_noise_features)}
        clashing = sorted(reserved & {spec.name for spec in feature_specs or []})
        if clashing:
            raise ValueError(f"Feature names {clashing} are reserved (target and noise feature names).")
        self.mode = mode
        self.class_balance = class_balance
        self.feature_specs = list(feature_specs or [])
        self.n_noise_features = n_noise_features
        self.noise_feature_std = noise_feature_std
        self.link_function = link_function
        self.label_noise = label_noise
        self.dag = self._build_dag()
        self.generator = DataGenerator(self.dag, seed)
        self.intercept: float | None = None
        if mode == "causal":
            self.set_intercept(self._calibrate_intercept() if intercept is None else intercept)

    @property
    def clean_label(self) -> str:
        """Name of the node holding the label before label noise."""
        return CLEAN_TARGET if self.label_noise > 0 else TARGET

    @property
    def feature_names(self) -> list[str]:
        """Feature columns: informative features (in specification order), then noise features."""
        return [spec.name for spec in self.feature_specs] + [f"noise_{i}" for i in range(self.n_noise_features)]

    def _build_dag(self) -> DAG:
        """Translate the feature specifications into a DAG with target ``y``."""
        dag = DAG()
        link = "probit" if self.link_function == "probit" else "logit"
        if self.mode == "generative":
            dag.add_categorical_node(self.clean_label, ["0", "1"], [1 - self.class_balance, self.class_balance])
        for spec in self.feature_specs:
            if spec.noise is not None:
                dag.add_node(spec.name, noise=spec.noise, output_transform=spec.output_transform)
            else:
                dag.add_node(spec.name, noise_std=spec.noise_std, output_transform=spec.output_transform)
        for i in range(self.n_noise_features):
            dag.add_node(f"noise_{i}", noise_std=self.noise_feature_std)

        names = {spec.name for spec in self.feature_specs}
        for spec in self.feature_specs:
            for parent, weight, transform in zip(
                spec.parents, spec.parent_weights, spec.parent_transforms, strict=True
            ):
                if parent not in names:
                    raise ValueError(f"Feature '{spec.name}' depends on unknown feature '{parent}'.")
                dag.add_edge(parent, spec.name, weight=weight, transform=transform)

        if self.mode == "generative":
            for spec in self.feature_specs:
                if spec.loc_by_class != (0.0, 0.0):
                    loc_0, loc_1 = spec.loc_by_class
                    dag.add_edge(self.clean_label, spec.name, weights={"0": loc_0, "1": loc_1})
        else:
            dag.add_categorical_node(self.clean_label, ["0", "1"], link=link)
            self._label_mechanism_of(dag).intercepts = [0.0, 0.0]  # set by set_intercept
            for spec in self.feature_specs:
                if spec.weight_to_y != 0:
                    transforms = {"1": spec.transform_to_y} if spec.transform_to_y is not None else None
                    dag.add_edge(spec.name, self.clean_label, weights={"1": spec.weight_to_y}, transforms=transforms)

        if self.label_noise > 0:
            # Observed y: P(y=1 | clean=0) = e and P(y=1 | clean=1) = 1 - e. With baseline
            # log-odds logit(e), the clean label must add logit(1-e) - logit(e) = 2 logit(1-e).
            noise = self.label_noise
            dag.add_categorical_node(TARGET, ["0", "1"], [1 - noise, noise])
            flip_weight = 2 * np.log((1 - noise) / noise)
            dag.add_edge(self.clean_label, TARGET, weights={"1": {"1": flip_weight}})
        return dag

    def _label_mechanism(self) -> CategoricalMechanism:
        """Return the mechanism of the clean label node."""
        return self._label_mechanism_of(self.dag)

    def _label_mechanism_of(self, dag: DAG) -> CategoricalMechanism:
        """Return the mechanism of the clean label node of ``dag``."""
        mechanism = dag.nodes[self.clean_label].mechanism
        assert isinstance(mechanism, CategoricalMechanism)
        return mechanism

    def _link_cdf(self, linear_predictor: np.ndarray | float) -> np.ndarray:
        """Map a linear predictor to ``P(y=1)`` with the chosen link."""
        if self.link_function == "probit":
            from scipy.stats import norm

            return norm.cdf(linear_predictor)
        return 1.0 / (1.0 + np.exp(-np.clip(linear_predictor, -500, 500)))

    def _calibrate_intercept(self) -> float:
        """Find the intercept giving ``mean P(y=1) = class_balance`` (causal mode).

        Features are simulated once with a fixed seed; the intercept is then the
        root of ``mean(link(eta + intercept)) - class_balance``.
        """
        try:
            from scipy.optimize import brentq
        except ImportError:
            raise ImportError("scipy is required to calibrate the intercept; pass `intercept` instead.") from None
        values = self.generator.simulate(CALIBRATION_SAMPLES, np.random.default_rng(42))
        scores = self._label_mechanism().parent_scores(values, CALIBRATION_SAMPLES)
        linear_predictor = scores[:, 1] - scores[:, 0]

        def balance_error(intercept: float) -> float:
            """Return the share of y=1 implied by ``intercept``, minus the target."""
            return float(np.mean(self._link_cdf(linear_predictor + intercept)) - self.class_balance)

        # With b = -(max|eta| + 40) every probability is below link(-40) ~ 0 (above 1 - link(-40)
        # for +b), so the root is always inside this bracket, whatever the weights.
        bound = float(np.max(np.abs(linear_predictor), initial=0.0)) + 40.0
        return float(brentq(balance_error, -bound, bound))

    def set_intercept(self, intercept: float) -> None:
        """Set the causal-mode intercept, stored as the score of y=1 (exact, any size)."""
        if self.mode != "causal":
            raise ValueError("The intercept only exists in causal mode.")
        if not np.isfinite(intercept):
            raise ValueError(f"The intercept must be finite, got {intercept}.")
        self._label_mechanism().intercepts = [0.0, float(intercept)]
        self.intercept = float(intercept)

    def _format(self, data: pd.DataFrame) -> pd.DataFrame:
        """Keep feature columns and the observed label (as int 0/1)."""
        formatted = data[self.feature_names].copy()
        formatted[TARGET] = data[TARGET].cat.codes.astype(int)
        return formatted

    def sample(self, n: int) -> pd.DataFrame:
        """Draw n samples: feature columns and the label ``y``."""
        return self._format(self.generator.sample(n))

    def generate_batch(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw n samples as arrays ``(X, y)``, X of shape (n, n_features)."""
        data = self.sample(n)
        return data[self.feature_names].to_numpy(), data[TARGET].to_numpy()

    def sample_interventional(self, n: int, interventions: dict[str, float | str]) -> pd.DataFrame:
        """Draw n samples under interventions, e.g. ``{"f0": 2.0}``.

        In causal mode the share of y=1 shifts by the causal effect. In
        generative mode, intervening on a feature leaves y unchanged (y is its cause).
        """
        return self._format(self.generator.sample_interventional(n, interventions))

    def sample_counterfactuals(self, n: int, scenarios: dict[str, dict[str, float | str]]) -> dict[str, pd.DataFrame]:
        """Draw the same n units under several interventions (see ``DataGenerator``)."""
        worlds = self.generator.sample_counterfactuals(n, scenarios)
        return {label: self._format(data) for label, data in worlds.items()}

    def describe(self) -> str:
        """Return the settings followed by the DAG description."""
        header = [
            f"ClassificationDataGenerator (mode={self.mode})",
            f"class balance (clean label): {self.class_balance}",
            f"features: {len(self.feature_specs)} informative, {self.n_noise_features} noise",
        ]
        if self.mode == "causal":
            header.append(f"link: {self.link_function}, intercept: {self.intercept:.4f}")
        if self.label_noise > 0:
            header.append(f"label noise: {self.label_noise}")
        return "\n".join(header) + "\n\n" + self.dag.describe()

    def show_equations(self) -> str:
        """Return the structural equations, target included."""
        return self.dag.show_equations()

    def plot(self, figsize: tuple[float, float] = (10, 8), show_weights: bool = True) -> tuple[Figure, Axes]:
        """Plot the DAG with the label node(s) highlighted."""
        return self.dag.plot(figsize=figsize, show_weights=show_weights, highlight=[TARGET, CLEAN_TARGET])
