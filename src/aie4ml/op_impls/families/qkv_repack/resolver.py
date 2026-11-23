from __future__ import annotations

from ....aie_types import QuantIntent
from ....ir.graph import input_tensor_for_role
from ...family_registry import FamilyResolver, family_resolver


@family_resolver('qkv_repack')
class QKVRepackFamilyResolver(FamilyResolver):
    op_type = 'qkv_repack'

    def validate_structure(self, node, _device) -> None:
        x = input_tensor_for_role(node, 'input')
        y = node.outputs[0]
        if len(node.inputs) != 1 or len(node.outputs) != 1 or tuple(x.shape) != tuple(y.shape):
            raise ValueError(f'{node.name}: repack must preserve the one input shape.')
        if len(x.shape) != 2 or x.shape[0] % 4 or x.shape[1] % 64:
            raise ValueError(f'{node.name}: expected [rows divisible by 4, columns divisible by 64].')
        if not isinstance(x.precision, QuantIntent) or not isinstance(y.precision, QuantIntent):
            raise ValueError(f'{node.name}: input/output must have QDQ int8 intent.')
        if x.precision != y.precision or x.precision.width != 8 or not x.precision.signed:
            raise ValueError(f'{node.name}: the copy must preserve signed int8 codes and quantization scale.')