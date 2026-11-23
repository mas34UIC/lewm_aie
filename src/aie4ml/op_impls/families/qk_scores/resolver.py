from __future__ import annotations

from ....aie_types import QuantIntent
from ....ir.graph import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver


@family_resolver('qk_scores')
class QKScoresFamilyResolver(FamilyResolver):
    op_type = 'qk_scores'

    def macs(self, node) -> int:
        m = node.metadata
        return int(m['candidates']) * int(m['heads']) * int(m['tokens']) ** 2 * int(m['head_dim'])

    def validate_structure(self, node, _device) -> None:
        x = input_tensor_for_role(node, 'qkv')
        y = node.outputs[0]
        c, t, h, d = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads', 'head_dim'))
        if (t, h, d, int(node.metadata['scale_shift'])) != (3, 16, 64, 3):
            raise ValueError(f'{node.name}: QK prototype supports 3 tokens, 16 heads, width 64, 1/8 scale.')
        if tuple(x.shape) != (c * t, 3 * h * d) or tuple(y.shape) != (c, h * t * t):
            raise ValueError(f'{node.name}: wrong QKV/score shapes: {x.shape}, {y.shape}.')
        if not isinstance(x.precision, QuantIntent) or not isinstance(y.precision, QuantIntent):
            raise ValueError(f'{node.name}: QKV and score tensors need QDQ integer precision.')
        if (x.precision.width, y.precision.width) != (8, 8) or not (x.precision.signed and y.precision.signed):
            raise ValueError(f'{node.name}: initial kernel accepts and emits signed int8 only.')