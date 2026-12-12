# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DataGenerator is a Python package for generating synthetic data from Directed Acyclic Graphs (DAGs) based on structural causal models. It supports:

- **Causal data generation**: Define DAGs with nodes (variables) and edges (causal relationships), then sample from structural equations
- **Classification data generation**: Create synthetic classification datasets with controlled class imbalance, feature dependencies, and causal/generative modes
- **Interventions (do-calculus)**: Generate interventional data by fixing variables to specific values
- **Non-linear transformations**: Apply transforms (quadratic, sigmoid, tanh, etc.) to causal relationships

## Package Structure

```
datagenerator/
├── __init__.py              # Public API exports
├── core/
│   ├── mechanisms.py        # ParentTerm, ContinuousMechanism, CategoricalMechanism (a node's equation)
│   ├── graph.py             # Node, DAG: structure, topological order, interventions
│   ├── edges.py             # validation of add_edge arguments -> ParentTerm(s)
│   └── sampler.py           # DataGenerator: sample, sample_interventional, sample_counterfactuals
├── components/
│   ├── noise.py             # NoiseGenerator hierarchy, noise_from_std
│   └── transforms.py        # Transform classes + get_transform() factory
├── builders/
│   ├── patterns.py          # create_chain/fork/collider/mediator/instrument
│   ├── random.py            # create_random_dag, create_random_classification
│   └── classification.py    # FeatureSpec, ClassificationDataGenerator (a DAG with target y)
└── display/
    ├── text.py              # describe, show_equations, to_ascii
    └── plot.py              # plot_dag (matplotlib)
```

See `documentation.md` for the architecture and design decisions.

## Architecture

- Each node owns a **mechanism** (its structural equation). The DAG stores no edge list:
  a node's parents are the parents of its mechanism's terms.
- `DataGenerator.simulate` draws every node's noise **before** checking for an
  intervention, so the random stream is identical across interventions. This is what
  makes `sample_counterfactuals` exact; keep it that way when adding mechanisms.
- Categorical values are integer codes internally, `pd.Categorical` in output DataFrames.
  Categoricals are sampled by Gumbel-max (logit) or a latent threshold (probit, binary only).
- `ClassificationDataGenerator` only builds a DAG and delegates to `DataGenerator`;
  label noise is a categorical -> categorical edge `y_clean -> y`.

## Commands

```bash
uv sync --dev                       # dev group includes scipy and matplotlib
uv run pytest                       # tests with coverage
uv run ruff check datagenerator tests && uv run ruff format --check datagenerator tests
uv run ty check datagenerator tests
```

## Dependencies

- **Required**: `numpy`, `pandas`
- **Optional** (`full` extra): `matplotlib` (plots), `scipy` (probit link, intercept calibration)
- Docstrings follow the NumPy convention (enforced by ruff).

## Key Patterns

- DAG methods return `self` for method chaining: `dag.add_node("X").add_node("Y").add_edge("X", "Y")`
- Transforms can be specified by name string or instance: `transform="quadratic"` or `transform=PolynomialTransform(degrees=[2])`
- Interventions are temporary with `sample_interventional()` / `sample_counterfactuals()` or persistent with `dag.intervene()`
- Every sampling method returns a pandas DataFrame
