from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ...utils import ParallelismConfig, TensorView


@dataclass(frozen=True)
class CausalSoftmaxConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    io_views: Dict[str, TensorView]
    candidates: int
    tokens: int
    heads: int
    cols: int
    score_frac: int
    exp_lut: tuple[int, ...]
    alternating_horizontal: bool