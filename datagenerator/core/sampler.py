"""Sampling from a DAG: observational, interventional and counterfactual data."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pandas as pd

from datagenerator.core.graph import DAG
from datagenerator.core.mechanisms import CategoricalMechanism


class DataGenerator:
    """Draw data from the structural equations of a DAG.

    Nodes are computed parents-first. Each node first draws its exogenous noise,
    then either evaluates its mechanism or, if intervened, takes the fixed value.
    The noise is drawn in both cases, so two samples from the same random state
    share the noise of every node: this makes ``sample_counterfactuals`` exact.

    Parameters
    ----------
    dag : DAG
        The model to sample from.
    seed : int, optional
        Seed of the random generator, for reproducibility.
    """

    def __init__(self, dag: DAG, seed: int | None = None) -> None:
        """Store the DAG and create the random generator."""
        self.dag = dag
        self.rng = np.random.default_rng(seed)

    def simulate(self, n: int, rng: np.random.Generator | None = None) -> dict[str, np.ndarray]:
        """Compute every node for n samples and return the raw arrays.

        Parameters
        ----------
        n : int
            Number of samples.
        rng : numpy.random.Generator, optional
            Random generator; defaults to the generator's own.

        Returns
        -------
        dict of str to ndarray
            Node values; categorical nodes as integer category codes.
        """
        rng = self.rng if rng is None else rng
        values: dict[str, np.ndarray] = {}
        for name in self.dag.topological_order():
            node = self.dag.nodes[name]
            noise = node.mechanism.draw_noise(n, rng)  # drawn even when intervened
            if node.intervention is None:
                values[name] = node.mechanism.evaluate(values, noise)
            else:
                values[name] = node.mechanism.constant(node.intervention, n)
        return values

    def sample(self, n: int) -> pd.DataFrame:
        """Draw n observational samples.

        Parameters
        ----------
        n : int
            Number of samples.

        Returns
        -------
        pandas.DataFrame
            One column per node in topological order; categoricals as ``pd.Categorical``.
        """
        return self.to_dataframe(self.simulate(n))

    def sample_interventional(self, n: int, interventions: dict[str, float | str]) -> pd.DataFrame:
        """Draw n samples under temporary interventions; the DAG is left unchanged.

        Parameters
        ----------
        n : int
            Number of samples.
        interventions : dict
            ``{node: value}``; category label for categorical nodes.

        Returns
        -------
        pandas.DataFrame
            Samples under the interventions.
        """
        with self.temporary_interventions(interventions):
            return self.sample(n)

    def sample_counterfactuals(self, n: int, scenarios: dict[str, dict[str, float | str]]) -> dict[str, pd.DataFrame]:
        """Draw the same n units under several interventions, sharing all noise.

        Row i is the same unit in every scenario, so differences between scenarios
        are exact individual causal effects. An empty dict adds no intervention
        (the factual world, unless the DAG holds persistent interventions).
        Categorical counterfactuals follow the Gumbel-max mechanism (logit link) or
        the latent-threshold mechanism (probit link): a modelling choice data cannot
        identify, but independent of category order and counterfactually stable.

        Parameters
        ----------
        n : int
            Number of units.
        scenarios : dict
            ``{label: interventions}``, e.g. ``{"treated": {"T": "1"}, "control": {"T": "0"}}``.

        Returns
        -------
        dict of str to pandas.DataFrame
            One DataFrame per scenario.
        """
        shared_seed = int(self.rng.integers(np.iinfo(np.int64).max))  # differs between calls
        results: dict[str, pd.DataFrame] = {}
        for label, interventions in scenarios.items():
            with self.temporary_interventions(interventions):
                values = self.simulate(n, np.random.default_rng(shared_seed))
            results[label] = self.to_dataframe(values)
        return results

    @contextmanager
    def temporary_interventions(self, interventions: dict[str, float | str]) -> Iterator[None]:
        """Apply interventions inside a ``with`` block, then restore the previous state.

        Every intervention is validated before anything changes.

        Parameters
        ----------
        interventions : dict
            ``{node: value}``; category label for categorical nodes.
        """
        for name, value in interventions.items():
            self.dag.check_intervention(name, value)
        saved = {name: node.intervention for name, node in self.dag.nodes.items()}
        try:
            for name, value in interventions.items():
                self.dag.intervene(name, value)
            yield
        finally:
            for name, value in saved.items():
                self.dag.nodes[name].intervention = value

    def to_dataframe(self, values: dict[str, np.ndarray]) -> pd.DataFrame:
        """Convert raw arrays from ``simulate`` into a DataFrame with category labels.

        Parameters
        ----------
        values : dict of str to ndarray
            Raw node values.

        Returns
        -------
        pandas.DataFrame
            Columns in topological order; categoricals as ``pd.Categorical``.
        """
        columns: dict[str, np.ndarray | pd.Categorical] = {}
        for name in self.dag.topological_order():
            mechanism = self.dag.nodes[name].mechanism
            if isinstance(mechanism, CategoricalMechanism):
                columns[name] = pd.Categorical.from_codes(values[name], categories=mechanism.categories)
            else:
                columns[name] = values[name]
        return pd.DataFrame(columns)

    def show_equations(self) -> str:
        """Return the structural equations in mathematical notation."""
        return self.dag.show_equations()
