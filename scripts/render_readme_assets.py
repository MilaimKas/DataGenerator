"""Render the figures and text outputs shown in the README.

Each ``render_*`` function runs one README snippet with a fixed seed, saves its
figures to ``docs/images/`` and returns the text output to paste under the
snippet. Run with ``uv run python scripts/render_readme_assets.py``; the text
blocks are printed to stdout, one per README section.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # file output only, no window

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from datagenerator import (
    DAG,
    ClassificationDataGenerator,
    CompositeTransform,
    DataGenerator,
    FeatureSpec,
    GaussianNoise,
    LaplacianNoise,
    MixtureNoise,
    PolynomialTransform,
    SigmoidTransform,
    create_chain,
    create_collider,
    create_fork,
    create_instrument,
    create_mediator,
)

IMAGE_DIRECTORY = Path(__file__).resolve().parent.parent / "docs" / "images"
N_SAMPLES = 1000


def save(figure: plt.Figure, name: str) -> None:
    """Save a figure as ``docs/images/<name>.png`` and close it.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        The figure to save.
    name : str
        File name without extension.
    """
    figure.savefig(IMAGE_DIRECTORY / f"{name}.png", dpi=110, bbox_inches="tight")
    plt.close(figure)


def render_basic() -> str:
    """Render the confounded DAG with a categorical child: DAG plot and X-Y scatter.

    Returns
    -------
    str
        The ``data.head()`` text.
    """
    dag = DAG()
    dag.add_node("Z", noise_std=1.0)
    dag.add_node("X", noise_std=0.5)
    dag.add_node("Y", noise_std=0.5)
    dag.add_edge("Z", "X", weight=0.8)
    dag.add_edge("Z", "Y", weight=0.6)
    dag.add_edge("X", "Y", weight=1.0, transform="quadratic")
    dag.add_categorical_node("cat", categories=["A", "B", "C"])
    dag.add_edge("X", "cat", weights={"A": 0.8, "B": -0.3, "C": 0.5}, transforms={"C": "exponential"})

    generator = DataGenerator(dag, seed=42)
    data = generator.sample(n=N_SAMPLES)

    figure, _ = generator.dag.plot(figsize=(6, 4.5), show_weights=True)
    save(figure, "basic_dag")

    # Left: the quadratic X -> Y effect. Right: how X shifts the category probabilities.
    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.scatter(data["X"], data["Y"], s=6, alpha=0.5)
    left.set_xlabel("X")
    left.set_ylabel("Y")
    left.set_title("Y = 0.6 Z + X² + ε")
    x_bins = pd.cut(data["X"], bins=np.linspace(-2, 2, 11))
    category_share = pd.crosstab(x_bins, data["cat"], normalize="index")
    bin_centers = [interval.mid for interval in category_share.index]
    right.stackplot(bin_centers, category_share.T.to_numpy(), labels=category_share.columns, alpha=0.8)
    right.set_xlabel("X")
    right.set_ylabel("share of each category")
    right.set_title("cat given X")
    right.legend(loc="upper left")
    save(figure, "basic_scatter")

    return data.head().round(3).to_string()


def render_classification() -> tuple[str, ClassificationDataGenerator]:
    """Render the generative classifier: data head, class balance and DAG plot.

    Returns
    -------
    tuple of (str, ClassificationDataGenerator)
        The text output and the generator (reused by the visualization section).
    """
    gen_class = ClassificationDataGenerator(
        mode="generative",
        class_balance=0.1,
        feature_specs=[
            FeatureSpec("f0", loc_by_class=(0.0, 2.0), noise_std=1.0),
            FeatureSpec("f1", loc_by_class=(-0.5, 1.0), noise_std=1.0),
            FeatureSpec("f2", parents=["f0", "f1"], parent_weights=[1.0, 0.5], output_transform="tanh", noise_std=0.5),
        ],
        n_noise_features=3,
        label_noise=0.05,
        seed=42,
    )
    data = gen_class.sample(N_SAMPLES)
    _, y = gen_class.generate_batch(N_SAMPLES)

    figure, _ = gen_class.plot(figsize=(7, 5))
    save(figure, "classification_dag")

    text = f"{data.head().round(3).to_string()}\nfraction of positive labels: {y.mean():.3f}"
    return text, gen_class


def render_patterns() -> None:
    """Render one small DAG plot per causal pattern (plot_dag makes its own figure)."""
    patterns = {
        "pattern_chain": create_chain(n_nodes=3),
        "pattern_fork": create_fork(n_children=2),
        "pattern_collider": create_collider(n_parents=2),
        "pattern_mediator": create_mediator(direct_effect=0.5, indirect_effect_xm=1.0, indirect_effect_my=0.8),
        "pattern_instrument": create_instrument(x_y_weight=2.0),
    }
    for name, dag in patterns.items():
        figure, _ = dag.plot(figsize=(3, 3), show_weights=True)
        save(figure, name)


def render_interventions() -> tuple[str, DataGenerator]:
    """Render Y under observation and under do(X=2), and the individual effect.

    Returns
    -------
    tuple of (str, DataGenerator)
        The mean and spread of the individual effect Y(X=2) - Y(X=0), and the
        generator (the README's visualization snippet runs after this section).
    """
    dag = DAG()
    dag.add_node("X", noise_std=1.0)
    dag.add_node("Y", noise_std=0.5)
    dag.add_edge("X", "Y", weight=1.0)
    generator = DataGenerator(dag, seed=42)

    observational = generator.sample(n=N_SAMPLES)
    interventional = generator.sample_interventional(n=N_SAMPLES, interventions={"X": 2.0})
    worlds = generator.sample_counterfactuals(
        n=N_SAMPLES,
        scenarios={"factual": {}, "high": {"X": 2.0}, "low": {"X": 0.0}},
    )
    individual_effect = worlds["high"]["Y"] - worlds["low"]["Y"]

    figure, axes = plt.subplots(figsize=(6, 4))
    bins = np.linspace(-4, 5, 50)
    axes.hist(observational["Y"], bins=bins, alpha=0.6, label="observational")
    axes.hist(interventional["Y"], bins=bins, alpha=0.6, label="do(X = 2)")
    axes.set_xlabel("Y")
    axes.set_ylabel("count")
    axes.legend()
    save(figure, "interventions")

    # Same noise in both worlds, so the effect is exactly the weight times the shift: 1.0 * 2.0
    text = f"individual effect: mean = {individual_effect.mean():.3f}, std = {individual_effect.std():.3f}"
    return text, generator


def render_transforms() -> str:
    """Render X against the three transformed children.

    Returns
    -------
    str
        The structural equations.
    """
    dag = DAG()
    dag.add_edge("X", "Y1", weight=1.0, transform="quadratic")
    dag.add_edge("X", "Y2", weight=1.0, transform=PolynomialTransform(degrees=[1, 2, 3]))
    dag.add_node("Y3", noise_std=0.1)  # small noise: sigmoid(0.5 X^2) only spans 0.5 to 1
    dag.add_edge(
        "X",
        "Y3",
        weight=1.0,
        transform=CompositeTransform([PolynomialTransform(degrees=[2]), SigmoidTransform(scale=0.5)]),
    )
    data = DataGenerator(dag, seed=42).sample(n=N_SAMPLES)

    # Noise-free curves E[Y | X], to separate the transform from the unit noise
    x_grid = np.linspace(data["X"].min(), data["X"].max(), 200)
    expected = {
        "Y1": x_grid**2,
        "Y2": x_grid + x_grid**2 + x_grid**3,
        "Y3": 1 / (1 + np.exp(-0.5 * x_grid**2)),
    }
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.5))
    for axis, column in zip(axes, ["Y1", "Y2", "Y3"], strict=True):
        axis.scatter(data["X"], data[column], s=6, alpha=0.4)
        axis.plot(x_grid, expected[column], color="black", linewidth=2, label="E[Y | X]")
        axis.set_xlabel("X")
        axis.set_title(column)
    axes[0].legend()
    save(figure, "transforms")

    return dag.show_equations()


def render_interactions() -> str:
    """Render a drug whose effect depends on age: DAG plot and per-patient effect against age.

    Returns
    -------
    str
        The structural equations, the average effect and the share of patients harmed.
    """
    dag = DAG()
    dag.add_node("age", noise_std=1.0)
    dag.add_node("dose", noise_std=1.0)
    dag.add_node("response", noise_std=0.3)
    dag.add_edge("dose", "response", weight=1.0)
    dag.add_edge("age", "response", weight=0.5)
    dag.add_interaction(["dose", "age"], "response", weight=-1.5)

    generator = DataGenerator(dag, seed=42)
    worlds = generator.sample_counterfactuals(
        n=N_SAMPLES,
        scenarios={"treated": {"dose": 1.0}, "untreated": {"dose": 0.0}},
    )
    effect = worlds["treated"]["response"] - worlds["untreated"]["response"]

    figure, _ = dag.plot(figsize=(5, 4), show_weights=True)
    save(figure, "interactions_dag")

    # Each dot is one simulated patient: their true effect of the drug against their age
    age = worlds["treated"]["age"]
    harmed = effect < 0
    figure, axes = plt.subplots(figsize=(6, 4))
    axes.scatter(age[~harmed], effect[~harmed], s=8, alpha=0.6, label="helped")
    axes.scatter(age[harmed], effect[harmed], s=8, alpha=0.6, color="tab:red", label="harmed")
    axes.axhline(0.0, color="black", linewidth=1)
    axes.axhline(effect.mean(), color="gray", linestyle="--", linewidth=1, label="average effect")
    axes.set_xlabel("age (0 = average)")
    axes.set_ylabel("effect of the drug on the response")
    axes.legend()
    save(figure, "interactions_effect")

    return f"{dag.show_equations()}\naverage effect: {effect.mean():.2f}\npatients harmed: {harmed.mean():.0%}"


def render_noise() -> tuple[str, DAG]:
    """Render the four noise distributions on a log scale to show the tails.

    Returns
    -------
    tuple of (str, DAG)
        The structural equations and the DAG (reused by the visualization section).
    """
    dag = DAG()
    dag.add_node("X", noise_std=1.0)
    dag.add_node("Y", noise_type="laplacian", noise_std=0.5)
    dag.add_node("Z", noise_type="student_t", noise_std=1.0, noise_params={"df": 3})
    dag.add_node(
        "W",
        noise=MixtureNoise(components=[GaussianNoise(std=1.0), LaplacianNoise(scale=2.0)], weights=[0.7, 0.3]),
    )
    data = DataGenerator(dag, seed=42).sample(n=20 * N_SAMPLES)  # more samples to resolve the tails

    figure, axes = plt.subplots(figsize=(6, 4))
    bins = np.linspace(-8, 8, 80)
    labels = {"X": "Gaussian", "Y": "Laplace", "Z": "Student-t (df=3)", "W": "Gaussian/Laplace mixture"}
    for column, label in labels.items():
        axes.hist(data[column], bins=bins, histtype="step", density=True, linewidth=1.5, label=label)
    axes.set_yscale("log")  # heavy tails are invisible on a linear scale
    axes.set_xlabel("noise value")
    axes.set_ylabel("density (log scale)")
    axes.legend(fontsize=8)
    save(figure, "noise")

    return dag.show_equations(), dag


def main() -> None:
    """Render every README asset and print the text blocks."""
    IMAGE_DIRECTORY.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 120)

    basic_text = render_basic()
    classification_text, gen_class = render_classification()
    render_patterns()
    interventions_text, generator = render_interventions()
    transforms_text = render_transforms()
    noise_text, noise_dag = render_noise()
    interactions_text = render_interactions()

    # The README's visualization snippet reuses objects from earlier sections
    visualization_text = "\n\n".join(
        [
            gen_class.dag.to_ascii(),
            noise_dag.describe(),
            gen_class.describe(),
            gen_class.show_equations(),
            generator.show_equations(),
        ]
    )

    sections = {
        "Basic DAG Data Generation": basic_text,
        "Classification Data": classification_text,
        "Interventions": interventions_text,
        "Non-linear Transforms": transforms_text,
        "Noise Distributions": noise_text,
        "Interactions": interactions_text,
        "Visualization": visualization_text,
    }
    for title, text in sections.items():
        print(f"===== {title} =====\n{text}\n")
    print(f"images written to {IMAGE_DIRECTORY}")


if __name__ == "__main__":
    main()
