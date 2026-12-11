"""Data generator for sampling from DAG structural equations."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

from .dag import DAG


class DataGenerator:
    """Generate synthetic data from a DAG using structural equations.

    For each node X with parents Pa(X), the structural equation is:
        X = sum_{P in Pa(X)} [weight_P * transform_P(P)] + noise_X

    Categorical variables are handled as groups of one-hot sub-nodes, sampled
    from softmax(log(baseline probabilities) + per-category parent scores) with
    the Gumbel-max trick: argmax_k(score_k + G_k), G_k ~ Gumbel(0, 1).

    Every node consumes the same random numbers whether or not it is intervened
    on. Two samples drawn from the same random state therefore share the noise of
    every node, which is what makes ``sample_counterfactuals`` exact.
    """

    def __init__(self, dag: DAG, seed: int | None = None):
        """Initialize the data generator.

        Args:
            dag: The DAG defining the causal structure.
            seed: Random seed for reproducibility.
        """
        self.dag = dag
        self.rng = np.random.default_rng(seed)

    def sample(
        self,
        n: int,
        return_dict: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Sample n data points from the DAG.

        Args:
            n: Number of samples.
            return_dict: If True, return dict with node names as keys.

        Returns:
            Either a 2D numpy array (n x num_columns, columns as in
            ``get_column_names()``, categoricals one-hot encoded) or a dict.
        """
        data = self._sample_with_rng(n, self.rng)
        if return_dict:
            return data
        return np.column_stack([data[name] for name in self.get_column_names()])

    def _sample_with_rng(self, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
        """Sample every (sub-)node in topological order using the given generator.

        Args:
            n: Number of samples.
            rng: Random generator; its draws are consumed identically whatever
                the interventions are.

        Returns:
            Dict from internal node name (categorical sub-nodes included) to values.
        """
        data: dict[str, np.ndarray] = {}
        processed_categoricals: set[str] = set()

        for name in self.dag._compute_topological_order():
            cat_name = self.dag.get_categorical_owner(name)
            if cat_name is not None:
                if cat_name not in processed_categoricals:
                    processed_categoricals.add(cat_name)
                    self._sample_categorical(cat_name, n, data, rng)
                continue

            node = self.dag.nodes[name]
            # Draw the noise even when intervened, to keep the random stream aligned
            noise = node.noise.sample(n, rng)

            if node.intervened:
                data[name] = np.full(n, node.intervention_value, dtype=float)
            else:
                value = np.zeros(n)
                for edge in self.dag.edges.get(name, []):
                    value += edge.compute_contribution(data[edge.source])
                data[name] = value + noise

        return data

    def _sample_categorical(
        self,
        cat_name: str,
        n: int,
        data: dict[str, np.ndarray],
        rng: np.random.Generator,
    ) -> None:
        """Sample a categorical variable and set its one-hot sub-node values.

        Args:
            cat_name: Name of the categorical variable.
            n: Number of samples.
            data: Shared data dict to write sub-node arrays into.
            rng: Random generator.
        """
        info = self.dag.categorical_nodes[cat_name]
        n_categories = len(info.categories)
        # One Gumbel draw per sample and category, drawn even when intervened (keeps the
        # stream aligned). These are the categorical's exogenous noise.
        gumbel_noise = rng.gumbel(size=(n, n_categories))

        if any(self.dag.nodes[sn].intervened for sn in info.sub_node_names):
            for sub_name in info.sub_node_names:
                data[sub_name] = np.full(n, self.dag.nodes[sub_name].intervention_value, dtype=float)
            return

        has_parents = any(self.dag.edges.get(sn) for sn in info.sub_node_names)
        if info.probabilities is None and not has_parents:
            raise ValueError(f"Root categorical '{cat_name}' has no probabilities defined.")

        # Scores: log baseline probabilities (per-category intercepts) + parent contributions
        scores = np.zeros((n, n_categories))
        if info.probabilities is not None:
            with np.errstate(divide="ignore"):  # log(0) = -inf gives probability 0
                scores += np.log(np.asarray(info.probabilities, dtype=float))
        for idx, sub_name in enumerate(info.sub_node_names):
            for edge in self.dag.edges.get(sub_name, []):
                scores[:, idx] += edge.compute_contribution(data[edge.source])

        if np.isnan(scores).any():
            raise ValueError(
                f"Scores of categorical '{cat_name}' contain NaN (e.g. 0 * inf from an overflowing "
                "transform such as exp). Check the transforms and weights of its incoming edges."
            )

        # Gumbel-max trick: argmax_k(score_k + G_k) is distributed as softmax(scores).
        # Unlike inverse-CDF sampling, the result does not depend on the order of the
        # categories, and it is counterfactually stable: under an intervention, a unit
        # only switches to a category whose score rose relative to its current one.
        choices = np.argmax(scores + gumbel_noise, axis=1)

        for idx, sub_name in enumerate(info.sub_node_names):
            data[sub_name] = (choices == idx).astype(float)

    @contextmanager
    def _temporary_interventions(self, interventions: dict[str, float | str]) -> Iterator[None]:
        """Apply interventions to the DAG for the duration of a ``with`` block.

        All names and values are validated before anything is changed, and the
        previous state is restored on exit, also after an error.

        Args:
            interventions: Dict of {node_name: value}; category name for categoricals.
        """
        for name, value in interventions.items():
            owner = self.dag.get_categorical_owner(name)
            if owner is not None:
                raise ValueError(f"'{name}' is an internal sub-node; intervene on '{owner}' with a category name.")
            if self.dag.is_categorical(name):
                categories = self.dag.categorical_nodes[name].categories
                if value not in categories:
                    raise ValueError(f"'{value}' is not a valid category for '{name}'. Options: {categories}")
            elif name in self.dag.nodes:
                if isinstance(value, str):
                    raise TypeError(
                        f"String value '{value}' is only valid for categorical nodes, but '{name}' is continuous."
                    )
            else:
                raise ValueError(f"Node '{name}' not in DAG")

        saved_state = {name: (node.intervened, node.intervention_value) for name, node in self.dag.nodes.items()}
        try:
            for name, value in interventions.items():
                self.dag.intervene(name, value)
            yield
        finally:
            for name, (was_intervened, old_value) in saved_state.items():
                self.dag.nodes[name].intervened = was_intervened
                self.dag.nodes[name].intervention_value = old_value

    def sample_interventional(
        self,
        n: int,
        interventions: dict[str, float | str],
        return_dict: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        """Sample with temporary interventions (doesn't modify the DAG).

        For categorical nodes, pass the category name as the value
        (e.g., ``{"Color": "R"}``).

        Args:
            n: Number of samples.
            interventions: Dict of {node_name: intervention_value}.
            return_dict: If True, return dict with node names as keys.

        Returns:
            Sampled data with interventions applied.
        """
        with self._temporary_interventions(interventions):
            return self.sample(n, return_dict=return_dict)

    def sample_counterfactuals(
        self,
        n: int,
        scenarios: dict[str, dict[str, float | str]],
    ) -> dict[str, pd.DataFrame]:
        """Sample the same n units under several interventions, with shared noise.

        Every scenario reuses the same exogenous noise for every node, so row i
        is the same unit in all scenarios. Differences between scenarios are then
        exact individual (unit-level) causal effects, e.g.
        ``out["treated"].Y - out["control"].Y``. An empty dict adds no intervention:
        it is the factual (observational) world, unless the DAG carries persistent
        interventions from ``dag.intervene``, which apply in every scenario.

        For categorical variables, counterfactuals follow the Gumbel-max mechanism.
        Data cannot identify this choice, but it is the standard one: it does not
        depend on category order and is counterfactually stable.

        Args:
            n: Number of units.
            scenarios: Dict from scenario label to interventions, e.g.
                ``{"factual": {}, "treated": {"T": "1"}, "control": {"T": "0"}}``.

        Returns:
            Dict from scenario label to a DataFrame as returned by ``to_dataframe``.
        """
        # One shared seed, drawn from the generator so successive calls differ
        shared_seed = int(self.rng.integers(np.iinfo(np.int64).max))
        results: dict[str, pd.DataFrame] = {}
        for label, interventions in scenarios.items():
            with self._temporary_interventions(interventions):
                data = self._sample_with_rng(n, np.random.default_rng(shared_seed))
            results[label] = self._collapse_categoricals(data)
        return results

    def show_equations(self) -> str:
        """Return the structural equations in mathematical notation."""
        return self.dag.show_equations()

    def get_column_names(self) -> list[str]:
        """Get the column names of the array returned by ``sample``.

        Categorical variables appear as their one-hot sub-columns
        (e.g. ``Color_R``, ``Color_G``). Use ``to_dataframe`` for one column per variable.
        """
        return list(self.dag._compute_topological_order())

    def to_dataframe(self, n: int) -> pd.DataFrame:
        """Sample and return as a pandas DataFrame.

        Categorical variables are collapsed from one-hot sub-columns
        into a single ``pd.Categorical`` column.
        """
        return self._collapse_categoricals(self.sample(n, return_dict=True))

    def _collapse_categoricals(self, data: dict[str, np.ndarray]) -> pd.DataFrame:
        """Build a DataFrame with one column per variable from sampled sub-node data.

        Args:
            data: Dict from internal node name to values, as from ``_sample_with_rng``.

        Returns:
            DataFrame in user-facing topological order, categoricals as ``pd.Categorical``.
        """
        columns: dict[str, np.ndarray | pd.Categorical] = {}
        for name in self.dag._get_user_facing_order():
            if self.dag.is_categorical(name):
                info = self.dag.categorical_nodes[name]
                one_hot = np.column_stack([data[sn] for sn in info.sub_node_names])
                indices = np.argmax(one_hot, axis=1)
                columns[name] = pd.Categorical(
                    [info.categories[i] for i in indices],
                    categories=info.categories,
                )
            else:
                columns[name] = data[name]
        return pd.DataFrame(columns)
