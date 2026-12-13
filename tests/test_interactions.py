"""Tests of interaction terms: evaluation, graph structure, duplicates, rollback, validation and display."""

from typing import Any

import numpy as np
import pytest

from datagenerator import (
    DAG,
    CustomTransform,
    DataGenerator,
    IdentityTransform,
    InteractionTerm,
    ParentTerm,
    get_transform,
)
from datagenerator.display.plot import edge_label

VALUES = {
    "X": np.array([1.0, 2.0, -1.0]),
    "Z": np.array([1.0, 0.5, 2.0]),
    "sex": np.array([0, 1, 1]),  # integer codes: 0 = M, 1 = F
}


def dag_with_categoricals() -> DAG:
    """Return a DAG with continuous X, Z and categorical sex (M/F) and cat (A/B)."""
    dag = DAG().add_node("X").add_node("Z")
    dag.add_categorical_node("sex", ["M", "F"], [0.5, 0.5])
    return dag.add_categorical_node("cat", ["A", "B"], [0.5, 0.5])


# ---------------------------------------------------------------- the term itself


def test_interaction_term_evaluates_the_product() -> None:
    """``weight * f(X) * 1[sex=F]`` matches the hand-computed values."""
    term = InteractionTerm(
        0.8,
        [
            ParentTerm("X", 1.0, get_transform("quadratic")),
            ParentTerm("sex", 1.0, parent_category="F", parent_category_code=1),
        ],
    )
    np.testing.assert_allclose(term.evaluate(VALUES), [0.0, 3.2, 0.8])
    assert term.parents == ["X", "sex"]
    assert term.notation() == "0.80 * X^2 * 1[sex=F]"
    assert InteractionTerm(-1.0, [ParentTerm("X", 1.0), ParentTerm("Z", 1.0)]).notation() == "-X * Z"
    assert InteractionTerm(1.0, [ParentTerm("X", 1.0), ParentTerm("Z", 1.0)]).notation() == "X * Z"


@pytest.mark.parametrize(
    ("weight", "factors", "message"),
    [
        (1.0, [ParentTerm("X", 1.0)], "at least two factors"),
        (1.0, [ParentTerm("X", 1.0), ParentTerm("X", 1.0)], "distinct parents"),
        (1.0, [ParentTerm("X", 2.0), ParentTerm("Z", 1.0)], "weight 1"),
        (np.inf, [ParentTerm("X", 1.0), ParentTerm("Z", 1.0)], "finite"),
    ],
)
def test_invalid_interaction_term_raises(weight: float, factors: list[ParentTerm], message: str) -> None:
    """One factor, a repeated parent, a weighted factor or an infinite weight are rejected."""
    with pytest.raises(ValueError, match=message):
        InteractionTerm(weight, factors)


def test_identity_transforms_compare_equal() -> None:
    """Duplicate detection compares transforms, so identities must be equal objects."""
    assert IdentityTransform() == IdentityTransform()


# ---------------------------------------------------------------- graph structure


def test_interaction_alone_creates_the_edges() -> None:
    """Both parents become parents of the target, but no main effect is added."""
    dag = DAG().add_interaction(["X", "Z"], "Y", weight=-1.5)
    assert dag.parents("Y") == ["X", "Z"]
    assert all(isinstance(term, InteractionTerm) for term in dag.terms_of("Y"))
    assert dag.topological_order().index("Y") == 2


@pytest.mark.parametrize("interaction_first", [True, False])
def test_main_effects_and_interaction_in_any_order(interaction_first: bool) -> None:
    """``Y = X + 0.5 Z - 1.5 X Z`` can be built with the interaction before or after the edges."""
    dag = DAG()
    if interaction_first:
        dag.add_interaction(["X", "Z"], "Y", weight=-1.5)
    dag.add_edge("X", "Y", weight=1.0).add_edge("Z", "Y", weight=0.5)
    if not interaction_first:
        dag.add_interaction(["X", "Z"], "Y", weight=-1.5)
    assert len(dag.terms_of("Y")) == 3
    assert dag.parents("Y") == ["X", "Z"]


def test_counterfactual_effect_is_exact_and_heterogeneous() -> None:
    """With ``Y = X - 1.5 X Z + 0.5 Z + e`` the individual effect of X is exactly ``1 - 1.5 Z``."""
    dag = DAG().add_node("X").add_node("Z").add_node("Y", noise_std=0.3)
    dag.add_edge("X", "Y").add_edge("Z", "Y", weight=0.5).add_interaction(["X", "Z"], "Y", weight=-1.5)
    worlds = DataGenerator(dag, seed=0).sample_counterfactuals(10_000, {"one": {"X": 1.0}, "zero": {"X": 0.0}})
    effect = worlds["one"]["Y"] - worlds["zero"]["Y"]
    np.testing.assert_allclose(effect, 1.0 - 1.5 * worlds["one"]["Z"], atol=1e-12)
    assert effect.std() > 1.0  # heterogeneous, unlike an additive model


def test_categorical_modifier_and_categorical_target() -> None:
    """``2 * X * 1[sex=F]`` in the score of B moves P(cat=B) for women only."""
    dag = dag_with_categoricals()
    dag.add_interaction(["X", "sex"], "cat", weight=2.0, parent_categories={"sex": "F"}, category="B")
    data = DataGenerator(dag, seed=0).sample(50_000)
    high_x = data["X"] > 1
    women_share = np.mean(data["cat"][high_x & (data["sex"] == "F")] == "B")
    men_share = np.mean(data["cat"][high_x & (data["sex"] == "M")] == "B")
    assert women_share > 0.9
    assert men_share == pytest.approx(0.5, abs=0.03)


# ---------------------------------------------------------------- duplicates and rollback


def test_same_interaction_twice_raises_in_any_order() -> None:
    """``X * Z`` and ``Z * X`` are the same term, also with an identical custom transform."""
    dag = DAG().add_interaction(["X", "Z"], "Y")
    dag.add_interaction(["X", "Z"], "Y", transforms={"X": CustomTransform(func=np.sin)})
    with pytest.raises(ValueError, match="already exists"):
        dag.add_interaction(["Z", "X"], "Y")
    with pytest.raises(ValueError, match="already exists"):
        dag.add_interaction(["Z", "X"], "Y", transforms={"X": CustomTransform(func=np.sin)})


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (get_transform("quadratic"), get_transform("identity")),
        (CustomTransform(func=np.sin), CustomTransform(func=np.cos)),
        (
            get_transform("threshold", threshold=0.0, below_value=0.0),
            get_transform("threshold", threshold=0.0, below_value=-1.0),
        ),
    ],
)
def test_different_transforms_are_different_interactions(first: Any, second: Any) -> None:
    """Transforms are compared as objects, not by their (possibly identical) notation."""
    dag = DAG().add_interaction(["X", "Z"], "Y", transforms={"X": first})
    dag.add_interaction(["X", "Z"], "Y", transforms={"X": second})
    assert len(dag.terms_of("Y")) == 2


def test_same_factors_in_another_category_score_are_allowed() -> None:
    """A categorical target compares duplicates within one category's score."""
    dag = dag_with_categoricals()
    dag.add_interaction(["X", "Z"], "cat", category="A").add_interaction(["X", "Z"], "cat", category="B")
    with pytest.raises(ValueError, match="already exists"):
        dag.add_interaction(["X", "Z"], "cat", category="B")


def test_cycle_rolls_back_terms_and_created_nodes() -> None:
    """A rejected interaction leaves neither its term nor the nodes it created."""
    dag = DAG().add_interaction(["X", "Z"], "Y")
    with pytest.raises(ValueError, match="cycle"):
        dag.add_interaction(["Y", "W"], "X")
    assert "W" not in dag.nodes
    assert dag.parents("X") == []
    with pytest.raises(ValueError, match="cycle"):
        dag.add_edge("Y", "Z")
    assert dag.parents("Z") == []


# ---------------------------------------------------------------- argument validation


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"parents": ["X", "sex"], "target": "Y"}, "is categorical"),
        (
            {"parents": ["X", "sex"], "target": "Y", "transforms": {"sex": "log"}, "parent_categories": {"sex": "F"}},
            "No transform for categorical parent",
        ),
        ({"parents": ["X", "Z"], "target": "Y", "parent_categories": {"X": "A"}}, "only for categorical parents"),
        ({"parents": ["X", "Z"], "target": "cat"}, "give the `category`"),
        ({"parents": ["X", "Z"], "target": "Y", "category": "B"}, "only for a categorical target"),
        ({"parents": ["X", "Z"], "target": "cat", "category": "C"}, "Unknown categories"),
        ({"parents": ["X", "sex"], "target": "Y", "parent_categories": {"sex": "Other"}}, "Unknown categories"),
        ({"parents": ["X", "Y"], "target": "Y"}, "own interaction"),
        ({"parents": ["X", "Z"], "target": "Y", "transforms": {"W": "log"}}, "keys must be parents"),
        ({"parents": ["X"], "target": "Y"}, "at least two factors"),
        ({"parents": ["X", "Z"], "target": "Y", "weight": float("nan")}, "finite"),
    ],
)
def test_invalid_interaction_arguments_raise(kwargs: dict[str, Any], message: str) -> None:
    """Each misuse of ``add_interaction`` raises with an explicit message and changes nothing."""
    dag = dag_with_categoricals()
    nodes_before = list(dag.nodes)
    with pytest.raises(ValueError, match=message):
        dag.add_interaction(**kwargs)
    assert list(dag.nodes) == nodes_before


# ---------------------------------------------------------------- display


def test_text_and_plot_labels_show_interactions() -> None:
    """``to_ascii`` lists all parents; edge labels add a multiplication sign for interactions."""
    dag = DAG().add_edge("X", "Y", weight=0.8).add_interaction(["X", "Z"], "Y", weight=-1.5)
    assert "X * Z --(-1.50 * X * Z)--> Y" in dag.to_ascii()
    assert "Y = 0.80 * X - 1.50 * X * Z + ε" in dag.show_equations()
    assert edge_label(dag, "X", "Y") == "0.80 ×"
    assert edge_label(dag, "Z", "Y") == "×"
