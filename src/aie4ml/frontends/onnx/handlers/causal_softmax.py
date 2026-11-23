"""Lower the LeWM three-token causal softmax without materializing a mask."""

from __future__ import annotations

from ..context import OnnxImportContext
from ..registry import onnx_handler
from ..utils import attr


@onnx_handler('LeWMCausalSoftmax')
def _causal_softmax(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    if node.domain != 'lewm' or len(node.input) != 1 or len(node.output) != 1:
        raise ValueError(f'{node_name}: expected lewm::LeWMCausalSoftmax with one input and output.')
    candidates = int(attr(node, 'candidates'))
    tokens = int(attr(node, 'tokens'))
    heads = int(attr(node, 'heads'))
    if candidates < 1 or (tokens, heads) != (3, 16):
        raise ValueError(f'{node_name}: the first kernel supports C>=1, T=3, H=16.')
    shape = (candidates, heads * tokens * tokens)
    if ctx.output_shape(node.input[0], node_name) != shape or ctx.output_shape(node.output[0], node_name) != shape:
        raise ValueError(f'{node_name}: both score and probability shapes must be {shape}.')
    source = ctx.canonical_source(node.input[0], node_name)
    ctx.emit(
        'causal_softmax', node_name, inputs=[source], outputs=[(node.output[0], shape, None)],
        roles=['scores'],
        metadata={
            'candidates': candidates, 'tokens': tokens, 'heads': heads,
            'layer_class': 'LeWMCausalSoftmax', 'source_class': 'LeWMCausalSoftmax',
            'source_layer': node_name,
        }, directives=directives,
    )