from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ...utils import ParallelismConfig, TensorView


@dataclass(frozen=True)
class QKVRepackConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    io_views: Dict[str, TensorView]
    rows_per_port: int
    cols: int
    alternating_horizontal: bool