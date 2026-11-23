from __future__ import annotations

from ....aie_types import QuantIntent, RoundingMode, SaturationMode
from ....ir.graph import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver


@family_resolver('value_product')
class ValueProductFamilyResolver(FamilyResolver):
    op_type = 'value_product'

    def validate_structure(self, node, _device) -> None:
        qkv = input_tensor_for_role(node, 'qkv')
        probabilities = input_tensor_for_role(node, 'probabilities')
        out = node.outputs[0]
        c, t, h, d = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads', 'head_dim'))
        if c < 1 or (t, h, d) != (3, 16, 64):
            raise ValueError(f'{node.name}: prototype supports C>=1, T=3, H=16, D=64.')
        if (tuple(qkv.shape), tuple(probabilities.shape), tuple(out.shape)) != (
                (c * t, 3 * h * d), (c, h * t * t), (c * t, h * d)):
            raise ValueError(f'{node.name}: expected [3C,3072], [C,144] -> [3C,1024].')
        if any(not isinstance(x.precision, QuantIntent) for x in (qkv, probabilities, out)):
            raise ValueError(f'{node.name}: all three tensors require explicit QDQ precision.')
        if (qkv.precision.width, qkv.precision.signed) != (8, True):
            raise ValueError(f'{node.name}: QKV must be signed int8.')
        if (probabilities.precision.width, probabilities.precision.signed,
                probabilities.precision.frac) != (8, False, 8):
            raise ValueError(f'{node.name}: probabilities must be unsigned uint8 Q8.')
        if (out.precision.width, out.precision.signed) != (8, True):
            raise ValueError(f'{node.name}: output must be signed int8.')
        if (out.precision.rounding, out.precision.saturation) != (RoundingMode.RND_CONV, SaturationMode.SAT):
            raise ValueError(f'{node.name}: output must use nearest-even rounding and saturation.')

    def macs(self, node) -> int:
        m = node.metadata
        return int(m['candidates']) * int(m['heads']) * int(m['tokens'])**2 * int(m['head_dim'])