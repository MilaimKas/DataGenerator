"""Structural equations ("mechanisms") of the nodes of a structural causal model.

Every node owns one mechanism, which computes the node's value from its parents'
values and its own exogenous noise::

    continuous:   X = g( sum_j term_j(parents) + noise )
    categorical:  C = argmax_k( baseline_k + sum_j term_jk(parents) + Gumbel_k )

A mechanism is split into two steps, ``draw_noise`` and ``evaluate``, so that
the sampler can draw the noise of every node in the same order whatever the
interventions are; this is what makes counterfactual sampling exact.

A term is either a ``ParentTerm`` (one parent, ``weight * f(X)``) or an
``InteractionTerm`` (a product of parents, ``weight * f(X) * g(Z)``). The graph
only records which parents a node reads; how they combine lives in the terms.

Categorical values are stored as integer codes (index into ``categories``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from datagenerator.components.noise import GaussianNoise, NoiseGenerator
from datagenerator.components.transforms import IdentityTransform, Transform

MAX_CATEGORIES: int = 10

Link = Literal["logit", "probit"]


@dataclass
class ParentTerm:
    """One additive term of a structural equation: ``weight * transform(parent)``.

    For a categorical parent the term reads the indicator ``1[parent == category]``.

    Attributes
    ----------
    parent : str
        Name of the parent node.
    weight : float
        Multiplicative weight of the term.
    transform : Transform
        Function applied to the parent value before weighting.
    parent_category : str or None
        For a categorical parent: the category whose indicator is read.
    parent_category_code : int or None
        Integer code of ``parent_category`` (set by the DAG).
    """

    parent: str
    weight: float
    transform: Transform = field(default_factory=IdentityTransform)
    parent_category: str | None = None
    parent_category_code: int | None = None

    def __post_init__(self) -> None:
        """Validate the weight."""
        if not np.isfinite(self.weight):
            raise ValueError(f"A term weight must be finite, got {self.weight}.")

    @property
    def parents(self) -> list[str]:
        """Return the parent read by this term, as a one-element list."""
        return [self.parent]

    def evaluate(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """Return the term's contribution for every sample.

        Parameters
        ----------
        values : dict of str to ndarray
            Values of the already computed nodes (categoricals as integer codes).

        Returns
        -------
        ndarray
            Contribution of this term, shape (n,).
        """
        parent_value = values[self.parent]
        if self.parent_category_code is not None:
            parent_value = (parent_value == self.parent_category_code).astype(float)
        return self.weight * self.transform(parent_value)

    def notation(self) -> str:
        """Return the term in mathematical notation, e.g. ``0.80 * X^2``."""
        variable = self.parent if self.parent_category is None else f"1[{self.parent}={self.parent_category}]"
        transformed = self.transform.math_notation(variable)
        if self.weight == 1.0:
            return transformed
        if self.weight == -1.0:
            return f"-{transformed}"
        return f"{self.weight:.2f} * {transformed}"


@dataclass
class InteractionTerm:
    """One additive term that multiplies several parents: ``weight * f1(P1) * f2(P2) * ...``.

    Each factor is a ``ParentTerm`` with weight 1, so a factor can carry its own
    transform and a categorical parent enters as its indicator ``1[parent == category]``.
    Main effects are separate ``ParentTerm`` objects: ``X + Z + X * Z`` is three terms.

    Attributes
    ----------
    weight : float
        Multiplicative weight of the product.
    factors : list of ParentTerm
        At least two factors on distinct parents, each with weight 1.
    """

    weight: float
    factors: list[ParentTerm]

    def __post_init__(self) -> None:
        """Validate the weight and the factors."""
        if not np.isfinite(self.weight):
            raise ValueError(f"An interaction weight must be finite, got {self.weight}.")
        if len(self.factors) < 2:
            raise ValueError(f"An interaction needs at least two factors, got {len(self.factors)}.")
        if len(set(self.parents)) != len(self.parents):
            # X * X is a transform of one parent (e.g. "quadratic"), not an interaction
            raise ValueError(f"Interaction factors must be distinct parents, got {self.parents}.")
        if any(factor.weight != 1.0 for factor in self.factors):
            raise ValueError("Interaction factors must have weight 1; put the weight on the interaction.")

    @property
    def parents(self) -> list[str]:
        """Return the parents of the factors, in order."""
        return [factor.parent for factor in self.factors]

    def evaluate(self, values: dict[str, np.ndarray]) -> np.ndarray:
        """Return the term's contribution for every sample.

        Parameters
        ----------
        values : dict of str to ndarray
            Values of the already computed nodes (categoricals as integer codes).

        Returns
        -------
        ndarray
            Contribution of this term, shape (n,).
        """
        product = self.factors[0].evaluate(values)
        for factor in self.factors[1:]:
            product = product * factor.evaluate(values)
        return self.weight * product

    def notation(self) -> str:
        """Return the term in mathematical notation, e.g. ``-1.50 * X * 1[sex=F]``."""
        product = " * ".join(factor.notation() for factor in self.factors)
        if self.weight == 1.0:
            return product
        if self.weight == -1.0:
            return f"-{product}"
        return f"{self.weight:.2f} * {product}"


Term = ParentTerm | InteractionTerm


def join_terms(parts: list[str]) -> str:
    """Join equation terms with " + ", writing "a - b" rather than "a + -b".

    Parameters
    ----------
    parts : list of str
        Terms in notation, e.g. ``["X", "-1.50 * X * Z"]``.

    Returns
    -------
    str
        The sum, e.g. ``"X - 1.50 * X * Z"``.
    """
    text = ""
    for index, part in enumerate(parts):
        if index == 0:
            text = part
        elif part.startswith("-"):
            text += f" - {part[1:]}"
        else:
            text += f" + {part}"
    return text


def remove_by_identity(terms: list[Term], term: Term) -> None:
    """Remove ``term`` itself from ``terms``; ``list.remove`` would drop the first equal term.

    Parameters
    ----------
    terms : list of Term
        The list to modify.
    term : Term
        The object to remove.

    Raises
    ------
    ValueError
        If ``term`` is not in the list.
    """
    for index, candidate in enumerate(terms):
        if candidate is term:
            del terms[index]
            return
    raise ValueError("Term not found in this equation.")


@dataclass
class ContinuousMechanism:
    """Structural equation of a continuous node: ``X = g(sum of terms + noise)``.

    Attributes
    ----------
    noise : NoiseGenerator
        Distribution of the exogenous noise.
    terms : list of Term
        Additive parent terms (single-parent or interaction).
    output_transform : Transform or None
        Optional function ``g`` applied to the sum (identity if None).
    """

    noise: NoiseGenerator = field(default_factory=GaussianNoise)
    terms: list[Term] = field(default_factory=list)
    output_transform: Transform | None = None

    def draw_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw the exogenous noise of n samples, shape (n,)."""
        return self.noise.sample(n, rng)

    def evaluate(self, values: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        """Compute the node's value from its parents and its noise.

        Parameters
        ----------
        values : dict of str to ndarray
            Values of the already computed nodes.
        noise : ndarray
            This node's noise, as returned by ``draw_noise``.

        Returns
        -------
        ndarray
            Node values, shape (n,).
        """
        total = noise.astype(float)
        for term in self.terms:
            total = total + term.evaluate(values)
        if self.output_transform is not None:
            total = self.output_transform(total)
        return total

    def add_term(self, term: Term, category: str | None = None) -> None:
        """Add a parent term; ``category`` must be None for a continuous node."""
        if category is not None:
            raise ValueError("A continuous node has no categories.")
        self.terms.append(term)

    def remove_term(self, term: Term, category: str | None = None) -> None:
        """Remove this exact term object (not merely an equal one)."""
        remove_by_identity(self.terms, term)

    def constant(self, value: float | str, n: int) -> np.ndarray:
        """Return the array of an intervention ``do(X = value)``."""
        if isinstance(value, (str, bool)) or not isinstance(value, (int, float, np.number)):
            raise TypeError(f"A continuous node can only be set to a number, got {value!r}.")
        if not np.isfinite(value):
            raise ValueError(f"An intervention value must be finite, got {value!r}.")
        return np.full(n, float(value))

    def equation(self, name: str) -> str:
        """Return the structural equation in mathematical notation."""
        parts = [term.notation() for term in self.terms] + [self.noise.math_notation()]
        right_hand_side = join_terms(parts)
        if self.output_transform is not None:
            right_hand_side = self.output_transform.math_notation(f"({right_hand_side})")
        return f"{name} = {right_hand_side}"


@dataclass
class CategoricalMechanism:
    """Structural equation of a categorical node.

    Each category k gets a score ``baseline_k + sum of its terms``. The baseline is
    given either as ``probabilities`` or directly as ``intercepts`` (scores); use
    intercepts for extreme baselines, which probabilities cannot represent in
    floating point (e.g. ``Phi(9)`` rounds to 1).

    - ``link="logit"`` (any number of categories): ``P(C=k) = softmax(scores)_k``,
      sampled with the Gumbel-max trick ``argmax_k(score_k + G_k)``. The baseline is
      ``log(p_k)``, so ``probabilities`` is the distribution when all terms are zero.
    - ``link="probit"`` (two categories only): ``C = 1[score_1 - score_0 + e > 0]``,
      ``e ~ N(0, 1)``. The baseline is ``Phi^-1(p_1)`` on the second category.

    Attributes
    ----------
    categories : list of str
        Category labels.
    probabilities : list of float or None
        Baseline probabilities (exact distribution of a root node).
    intercepts : list of float or None
        Baseline scores, instead of ``probabilities``. With neither, the baseline
        is uniform, which is only allowed for nodes with parents.
    link : {"logit", "probit"}
        Link between scores and probabilities.
    terms : dict of str to list of Term
        Additive parent terms of each category's score.
    """

    categories: list[str]
    probabilities: list[float] | None = None
    intercepts: list[float] | None = None
    link: Link = "logit"
    terms: dict[str, list[Term]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate categories, probabilities and link."""
        if not 2 <= len(self.categories) <= MAX_CATEGORIES:
            raise ValueError(f"A categorical node needs 2 to {MAX_CATEGORIES} categories, got {len(self.categories)}.")
        if not all(isinstance(category, str) for category in self.categories):
            raise TypeError(f"Category labels must be strings, got {self.categories}.")
        if len(set(self.categories)) != len(self.categories):
            raise ValueError(f"Duplicate categories found in {self.categories}.")
        if self.link not in ("logit", "probit"):
            raise ValueError(f"Unknown link '{self.link}'. Use 'logit' or 'probit'.")
        if self.link == "probit" and len(self.categories) != 2:
            raise ValueError("The probit link is only defined for two categories.")
        if self.probabilities is not None:
            if len(self.probabilities) != len(self.categories):
                raise ValueError(f"Got {len(self.probabilities)} probabilities for {len(self.categories)} categories.")
            if any(p < 0 for p in self.probabilities):
                raise ValueError("Probabilities must be non-negative.")
            if not np.isclose(sum(self.probabilities), 1.0):
                raise ValueError(f"Probabilities must sum to 1.0, got {sum(self.probabilities):.6f}.")
        if self.intercepts is not None:
            if self.probabilities is not None:
                raise ValueError("Give either probabilities or intercepts, not both.")
            if len(self.intercepts) != len(self.categories) or not np.isfinite(self.intercepts).all():
                raise ValueError(f"Need one finite intercept per category, got {self.intercepts}.")
        self.terms = {category: list(self.terms.get(category, [])) for category in self.categories}

    @property
    def all_terms(self) -> list[Term]:
        """Return the terms of every category in one list."""
        return [term for category in self.categories for term in self.terms[category]]

    def add_term(self, term: Term, category: str | None = None) -> None:
        """Add a parent term to the score of ``category``."""
        if category is None:
            raise ValueError("A term of a categorical node needs a category.")
        self.terms[category].append(term)

    def remove_term(self, term: Term, category: str | None = None) -> None:
        """Remove a parent term from the score of ``category``."""
        if category is None:
            raise ValueError("A term of a categorical node needs a category.")
        remove_by_identity(self.terms[category], term)

    def code_of(self, category: float | str) -> int:
        """Return the integer code of a category label; an integer like 1 matches "1"."""
        is_integer = isinstance(category, (int, np.integer)) and not isinstance(category, bool)
        label = str(category) if is_integer else category
        if label not in self.categories:
            raise ValueError(f"{category!r} is not a category. Options (strings): {self.categories}")
        return self.categories.index(str(label))

    def baseline_scores(self) -> np.ndarray:
        """Return the per-category intercepts (from ``intercepts`` or ``probabilities``), shape (k,)."""
        if self.intercepts is not None:
            return np.asarray(self.intercepts, dtype=float)
        if self.probabilities is None:
            return np.zeros(len(self.categories))
        if self.link == "probit":
            from scipy.stats import norm

            return np.array([0.0, norm.ppf(self.probabilities[1])])
        with np.errstate(divide="ignore"):  # log(0) = -inf: the category is never chosen
            return np.log(np.asarray(self.probabilities, dtype=float))

    def parent_scores(self, values: dict[str, np.ndarray], n: int) -> np.ndarray:
        """Return the summed parent terms of each category, shape (n, k)."""
        scores = np.zeros((n, len(self.categories)))
        for index, category in enumerate(self.categories):
            for term in self.terms[category]:
                scores[:, index] += term.evaluate(values)
        return scores

    def scores(self, values: dict[str, np.ndarray], n: int) -> np.ndarray:
        """Return baseline plus parent terms for each category, shape (n, k)."""
        scores = self.baseline_scores() + self.parent_scores(values, n)
        if np.isnan(scores).any():
            raise ValueError("Category scores contain NaN (e.g. -inf baseline plus an infinite term, or 0 * inf).")
        return scores

    def draw_noise(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw the exogenous noise: Gumbel (n, k) for logit, standard normal (n,) for probit."""
        if self.link == "probit":
            return rng.standard_normal(n)
        return rng.gumbel(size=(n, len(self.categories)))

    def evaluate(self, values: dict[str, np.ndarray], noise: np.ndarray) -> np.ndarray:
        """Compute the category codes from the parents and the noise.

        Parameters
        ----------
        values : dict of str to ndarray
            Values of the already computed nodes.
        noise : ndarray
            This node's noise, as returned by ``draw_noise``.

        Returns
        -------
        ndarray
            Integer category codes, shape (n,).
        """
        if self.probabilities is None and self.intercepts is None and not self.all_terms:
            raise ValueError("A root categorical node needs probabilities.")
        scores = self.scores(values, len(noise))
        if self.link == "probit":
            return (scores[:, 1] - scores[:, 0] + noise > 0).astype(int)
        # Gumbel-max: argmax(score + Gumbel) is distributed as softmax(score). The choice
        # does not depend on category order and is counterfactually stable.
        return np.argmax(scores + noise, axis=1)

    def category_probabilities(self, values: dict[str, np.ndarray], n: int) -> np.ndarray:
        """Return ``P(C = k | parents)`` for every sample, shape (n, k)."""
        scores = self.scores(values, n)
        if self.link == "probit":
            from scipy.stats import norm

            probability_one = norm.cdf(scores[:, 1] - scores[:, 0])
            return np.column_stack([1.0 - probability_one, probability_one])
        shifted = scores - scores.max(axis=1, keepdims=True)  # avoids overflow in exp
        exponentials = np.exp(shifted)
        return exponentials / exponentials.sum(axis=1, keepdims=True)

    def constant(self, value: float | str, n: int) -> np.ndarray:
        """Return the code array of an intervention ``do(C = category)``."""
        return np.full(n, self.code_of(value))

    def equation(self, name: str) -> str:
        """Return the structural equation in mathematical notation."""
        baseline = self.baseline_scores()
        has_parents = bool(self.all_terms)
        if not has_parents and self.probabilities is not None:
            parts = ", ".join(f"{c}={p:.2f}" for c, p in zip(self.categories, self.probabilities, strict=True))
            return f"{name} ~ Categorical({parts})"
        lines = [f"{name} ~ {'Probit' if self.link == 'probit' else 'Softmax'}(scores), where"]
        for index, category in enumerate(self.categories):
            has_baseline = self.probabilities is not None or self.intercepts is not None
            parts = [f"{baseline[index]:.2f}"] if has_baseline else []
            parts += [term.notation() for term in self.terms[category]]
            lines.append(f"  score_{category} = {join_terms(parts) or '0'}")
        return "\n".join(lines)


Mechanism = ContinuousMechanism | CategoricalMechanism
