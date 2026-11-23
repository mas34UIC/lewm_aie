"""Candidate-local P @ V, reading V from LeWM's existing fused QKV rows."""

from __future__ import annotations

from ..context import OnnxImportContext
from ..registry import onnx_handler
from ..utils import attr


@onnx_handler('LeWMValueProduct')
def _value_product(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    if node.domain != 'lewm' or len(node.input) != 2 or len(node.output) != 1:
        raise ValueError(f'{node_name}: expected lewm::LeWMValueProduct(QKV, probabilities) -> output.')
    c, t, h, d = (int(attr(node, key)) for key in ('candidates', 'tokens', 'heads', 'head_dim'))
    if c < 1 or (t, h, d) != (3, 16, 64):
        raise ValueError(f'{node_name}: prototype supports C>=1, T=3, H=16, D=64.')
    qkv_shape = (c * t, 3 * h * d)
    probability_shape = (c, h * t * t)
    output_shape = (c * t, h * d)
    for name, expected in zip((*node.input, node.output[0]),
                              (qkv_shape, probability_shape, output_shape)):
        if ctx.output_shape(name, node_name) != expected:
            raise ValueError(f'{node_name}: {name} must have shape {expected}.')
    qkv = ctx.canonical_source(node.input[0], node_name)
    probabilities = ctx.canonical_source(node.input[1], node_name)
    ctx.emit(
        'value_product', node_name,
        inputs=[qkv, probabilities], outputs=[(node.output[0], output_shape, None)],
        roles=['qkv', 'probabilities'],
        metadata={'candidates': c, 'tokens': t, 'heads': h, 'head_dim': d,
                  'layer_class': 'LeWMValueProduct', 'source_class': 'LeWMValueProduct',
                  'source_layer': node_name},
        directives=directives,
    )