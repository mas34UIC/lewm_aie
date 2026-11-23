from __future__ import annotations

from ....aie_types import QuantIntent
from ....ir.graph import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver


@family_resolver('causal_softmax')
class CausalSoftmaxFamilyResolver(FamilyResolver):
    op_type = 'causal_softmax'

    def validate_structure(self, node, _device) -> None:
        x = input_tensor_for_role(node, 'scores')
        y = node.outputs[0]
        c, t, h = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads'))
        shape = (c, h * t * t)
        if c < 1 or (t, h) != (3, 16) or tuple(x.shape) != shape or tuple(y.shape) != shape:
            raise ValueError(f'{node.name}: expected [C,144] scores and probabilities with T=3, H=16.')
        if not isinstance(x.precision, QuantIntent) or not isinstance(y.precision, QuantIntent):
            raise ValueError(f'{node.name}: input and output both require explicit QDQ precision.')
        if (x.precision.width, x.precision.signed) != (8, True):
            raise ValueError(f'{node.name}: expected signed int8 scores.')
        if (y.precision.width, y.precision.signed, y.precision.frac) != (8, False, 8):
            raise ValueError(f'{node.name}: expected unsigned uint8 Q8 probabilities.')