"""Scenarios traced by graphcode: ``uv run graphcode trace @<name>``.

Each function takes no arguments, builds what it needs and makes the call
to follow. This file is outside the package: it is run, never drawn.
"""

from datagenerator import DAG, DataGenerator


def dag_and_sample() -> None:
    """Build a small non-linear DAG (x -> y <- z), then sample 200 rows from it."""
    dag = DAG()
    dag.add_node("x").add_node("z", noise_type="laplacian", noise_std=0.5).add_node("y")
    dag.add_edge("x", "y", weight=2.0, transform="sigmoid")
    dag.add_edge("z", "y", weight=-1.0)
    DataGenerator(dag, seed=0).sample(200)
