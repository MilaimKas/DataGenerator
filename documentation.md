# DataGenerator: architecture guide

How the package is organised and why. For usage examples, see the README.

## 1. The model in one paragraph

A structural causal model (SCM) is a set of variables, each computed from its
parents and its own independent noise:

```
X_j = f_j(parents(X_j), ε_j)
```

The graph of "who is a parent of whom" must be acyclic (a DAG), so the
variables can be computed in topological order. Observational data comes from
running the equations; an intervention `do(X = x)` replaces the equation of X
by the constant x and leaves every other equation untouched.

## 2. Package layout

```
datagenerator/
├── core/
│   ├── mechanisms.py   ParentTerm, ContinuousMechanism, CategoricalMechanism
│   ├── graph.py        Node, DAG
│   ├── edges.py        build_edge_terms: edge arguments -> ParentTerm(s)
│   └── sampler.py      DataGenerator
├── components/
│   ├── noise.py        NoiseGenerator family, noise_from_std
│   └── transforms.py   Transform family, get_transform
├── builders/
│   ├── patterns.py     create_chain, create_fork, create_collider, ...
│   ├── random.py       create_random_dag, create_random_classification
│   └── classification.py  FeatureSpec, ClassificationDataGenerator
└── display/
    ├── text.py         describe, show_equations, to_ascii
    └── plot.py         plot_dag
```

Dependencies point one way: `components` <- `core` <- `builders`, and
`display` only reads a `DAG`. Nothing in `core` knows about classification.

## 3. Mechanisms: each node owns its equation

`f_j` is stored in the node, as a *mechanism*:

| Mechanism | Equation | Noise |
|---|---|---|
| `ContinuousMechanism` | `X = g(Σ terms + ε)` | any `NoiseGenerator` |
| `CategoricalMechanism`, logit | `C = argmax_k(baseline_k + Σ terms_k + G_k)` | Gumbel, one per category |
| `CategoricalMechanism`, probit (binary) | `C = 1[s_1 - s_0 + e > 0]` | standard normal |

A `ParentTerm` is `weight * transform(parent)`. For a categorical parent it
reads the indicator `1[parent == category]`. Categorical values are stored as
integer codes internally and turned into labels only in the output DataFrame.

The DAG keeps no separate edge list: the parents of a node are the parents of
its terms. `DAG.add_edge` validates the arguments (`core/edges.py`), adds the
terms to the target's mechanism, checks for a cycle, and rolls everything back
if there is one.

Every mechanism offers the same methods, which is all the sampler needs:

- `draw_noise(n, rng)`: the node's exogenous noise;
- `evaluate(values, noise)`: the equation, given the parents' values;
- `constant(value, n)`: the array of an intervention;
- `add_term` / `remove_term`: used by the DAG when edges change;
- `equation(name)`: the equation as text.

## 4. Sampling, and why counterfactuals are exact

`DataGenerator.simulate` visits the nodes in topological order. For each node
it **first draws the noise, then** either evaluates the mechanism or uses the
intervention value. Because the noise is drawn in both cases, the random
stream is consumed identically whatever the interventions are.

`sample_counterfactuals` runs `simulate` once per scenario from the same seed.
Every node then has the same noise in every scenario, so row i is the same
unit in all of them, and `Y(do(T=1)) - Y(do(T=0))` is that unit's exact causal
effect. This is Pearl's abduction-action-prediction, with the abduction step
free because the noise is known.

For categorical nodes the counterfactual depends on how noise enters the
equation, which data alone cannot determine. The Gumbel-max form is the
standard choice: it does not depend on category order, and it is
*counterfactually stable* (an intervention only moves a unit to a category
whose score rose relative to its current one).

## 5. Classification as a DAG

`ClassificationDataGenerator` only builds a DAG and delegates sampling:

| Setting | DAG |
|---|---|
| generative mode | binary root `y` with `P(y=1) = class_balance`; edges `y -> feature` with `weights={"0": loc_0, "1": loc_1}` |
| causal mode | features -> binary `y`; `weight_to_y` and `transform_to_y` become the terms of `y`'s score |
| intercept | baseline probabilities of `y`: `p_1 = link(intercept)`; calibrated by root-finding if not given |
| label noise e | clean label `y_clean` -> observed `y`, a categorical -> categorical edge with flip probability e |

Because it is an ordinary DAG, interventions and counterfactuals work in both
modes. In generative mode, intervening on a feature leaves `y` unchanged,
since `y` is the feature's cause.

## 6. Extension points

- **New noise or transform**: subclass `NoiseGenerator` or `Transform` in
  `components/`.
- **New kind of term** (e.g. interactions between parents): a term class with
  `evaluate(values)` and `notation()`, read by the existing mechanisms.
- **New kind of node** (e.g. text): a mechanism with the methods above; the
  sampler does not need to change.
- **Ground-truth quantities** (E[Y|X], Var(Y|X), effects): computed from the
  mechanisms by re-drawing noise while holding parents fixed.

## 7. Known limitation: no feedback loops

An SCM on a DAG cannot express X -> Y -> X. The two standard ways around it
(unrolling in time, or solving for an equilibrium) are described in the README.
