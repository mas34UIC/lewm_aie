from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ...utils import ParallelismConfig, TensorView


@dataclass(frozen=True)
class ValueProductConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    io_views: Dict[str, TensorView]
    candidates: int
    tokens: int
    heads: int
    head_dim: int
    qkv_cols: int
    probability_cols: int
    output_cols: int
    output_shift: int
    alternating_horizontal: bool