"""Candidate-local causal softmax registration."""

from . import resolver  # noqa: F401
from .causal_softmax import CausalSoftmaxOpImplVariant
from .config import CausalSoftmaxConfig

__all__ = ['CausalSoftmaxConfig', 'CausalSoftmaxOpImplVariant']