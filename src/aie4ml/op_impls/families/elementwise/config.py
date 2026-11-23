from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

from ...utils import MicrotileShape, ParallelismConfig, TensorView


@dataclass(frozen=True)
class AddFlags:
    transpose_lhs: bool
    transpose_rhs: bool
    use_relu: bool = False


@dataclass(frozen=True)
class AddConfig:
    precision: Dict[str, Any]
    parallelism: ParallelismConfig
    vec_size: int
    io_views: Dict[str, TensorView]
    shift: int
    accumulator_tag: Optional[str]
    rounding_mode: Optional[str]
    alternating_horizontal: bool
    #: The producer stagings the add lays every tensor out in, port for port; None for its own layout.
    adopted_staging: Optional[Tuple[Dict[str, Any], ...]] = None
    flags: AddFlags = AddFlags(transpose_lhs=False, transpose_rhs=False)
    microtile: Optional[MicrotileShape] = None

@dataclass(frozen=True)
class DynamicAffineConfig:
    """Resolved settings consumed by the dynamic affine graph and kernel."""

    # Keys: 'x', 'gain', 'shift', 'output'. Each value describes storage type
    # and fixed-point precision for that port.
    precision: Dict[str, Any]

    parallelism: ParallelismConfig
    vec_size: int
    io_views: Dict[str, TensorView]

    # acc = x_q * gain_q + (shift_q << bias_shift)
    # y_q = saturating_round(acc / 2**output_shift)
    bias_shift: int
    output_shift: int
    accumulator_tag: str
    rounding_mode: str

    alternating_horizontal: bool

    # Optional layout inheritance when a producer supplies compatible
    # staging, such as the tiled LayerNorm output.
    adopted_staging: Optional[Tuple[Dict[str, Any], ...]] = None
    microtile: Optional[MicrotileShape] = None
