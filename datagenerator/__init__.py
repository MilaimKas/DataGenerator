"""DataGenerator: synthetic data from structural causal models.

Every node of a DAG owns a structural equation (its mechanism); ``DataGenerator``
samples observational, interventional and counterfactual data from it.

Examples
--------
>>> from datagenerator import DAG, DataGenerator
>>> dag = DAG().add_node("Z").add_node("X", noise_std=0.5).add_node("Y", noise_std=0.5)
>>> _ = dag.add_edge("Z", "X", weight=0.8).add_edge("Z", "Y", weight=0.6)
>>> _ = dag.add_edge("X", "Y", transform="quadratic")
>>> data = DataGenerator(dag, seed=0).sample(1000)
>>> list(data.columns)
['Z', 'X', 'Y']
"""

from .builders.classification import ClassificationDataGenerator, FeatureSpec
from .builders.patterns import create_chain, create_collider, create_fork, create_instrument, create_mediator
from .builders.random import create_random_classification, create_random_dag
from .components.noise import (
    GaussianNoise,
    LaplacianNoise,
    MixtureNoise,
    NoiseGenerator,
    StudentTNoise,
    UniformNoise,
)
from .components.transforms import (
    CompositeTransform,
    CustomTransform,
    ExponentialTransform,
    IdentityTransform,
    LogTransform,
    PolynomialTransform,
    ReLUTransform,
    SigmoidTransform,
    SinusoidalTransform,
    TanhTransform,
    ThresholdTransform,
    Transform,
    get_transform,
)
from .core.graph import DAG, Node
from .core.mechanisms import CategoricalMechanism, ContinuousMechanism, InteractionTerm, ParentTerm, Term
from .core.sampler import DataGenerator

__all__ = [
    "DAG",
    "CategoricalMechanism",
    "ClassificationDataGenerator",
    "CompositeTransform",
    "ContinuousMechanism",
    "CustomTransform",
    "DataGenerator",
    "ExponentialTransform",
    "FeatureSpec",
    "GaussianNoise",
    "IdentityTransform",
    "InteractionTerm",
    "LaplacianNoise",
    "LogTransform",
    "MixtureNoise",
    "Node",
    "NoiseGenerator",
    "ParentTerm",
    "PolynomialTransform",
    "ReLUTransform",
    "SigmoidTransform",
    "SinusoidalTransform",
    "StudentTNoise",
    "TanhTransform",
    "Term",
    "ThresholdTransform",
    "Transform",
    "UniformNoise",
    "create_chain",
    "create_collider",
    "create_fork",
    "create_instrument",
    "create_mediator",
    "create_random_classification",
    "create_random_dag",
    "get_transform",
]
