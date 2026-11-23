"""Explicit LeWM QKV materialization: an identity numerically, a row retiler physically."""

from __future__ import annotations

from ..context import OnnxImportContext
from ..registry import onnx_handler


@onnx_handler('LeWMQKVRepack')
def _qkv_repack(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    if node.domain != 'lewm' or len(node.input) != 1 or len(node.output) != 1:
        raise ValueError(f'{node_name}: expected lewm::LeWMQKVRepack(input) -> output.')
    before = tuple(ctx.output_shape(node.input[0], node_name))
    after = tuple(ctx.output_shape(node.output[0], node_name))
    if before != after or len(before) != 2:
        raise ValueError(f'{node_name}: repack must preserve a 2-D shape, got {before} -> {after}.')
    ctx.require_order(node.input[0], (0, 1), node_name)
    source = ctx.canonical_source(node.input[0], node_name)
    ctx.set_order(node.output[0], None, node_name)
    ctx.emit(
        'qkv_repack', node_name,
        inputs=[source], outputs=[(node.output[0], after, source.precision)],
        roles=['input'],
        metadata={'layer_class': 'LeWMQKVRepack', 'source_class': 'LeWMQKVRepack',
                  'source_layer': node_name},
        directives=directives,
    )