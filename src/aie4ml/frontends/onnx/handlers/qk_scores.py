"""LeWM's deliberately narrow, candidate-local QK score primitive.

The AIE-only ONNX node consumes the *dequantized view* of a single int8 QKV
tensor. Its integer storage and scale are recovered from the preceding DQ.
The following Q/DQ pins the score output's integer storage and scale.
"""

from __future__ import annotations

from ..context import OnnxImportContext
from ..registry import onnx_handler
from ..utils import attr


@onnx_handler('LeWMQKScores')
def _qk_scores(ctx: OnnxImportContext, node, node_name: str, directives: dict) -> None:
    if node.domain != 'lewm':
        raise ValueError(f'{node_name}: LeWMQKScores requires ONNX domain "lewm".')
    if len(node.input) != 1 or len(node.output) != 1:
        raise ValueError(f'{node_name}: expected one QKV input and one score output.')

    candidates = int(attr(node, 'candidates'))
    tokens = int(attr(node, 'tokens'))
    heads = int(attr(node, 'heads'))
    head_dim = int(attr(node, 'head_dim'))
    scale_shift = int(attr(node, 'scale_shift'))
    expected_in = (candidates * tokens, 3 * heads * head_dim)
    expected_out = (candidates, heads * tokens * tokens)
    if candidates < 1 or (tokens, heads, head_dim, scale_shift) != (3, 16, 64, 3):
        raise ValueError(f'{node_name}: this prototype supports T=3, H=16, D=64 and 1/8 scaling.')
    if ctx.output_shape(node.input[0], node_name) != expected_in:
        raise ValueError(f'{node_name}: QKV must have shape {expected_in}.')
    if ctx.output_shape(node.output[0], node_name) != expected_out:
        raise ValueError(f'{node_name}: scores must have flattened shape {expected_out}.')

    # This kernel explicitly addresses rows and Q/K feature ranges; a folded
    # transpose/microtile cannot be interpreted as row-major QKV codes.
    source = ctx.canonical_source(node.input[0], node_name)
    ctx.emit(
        'qk_scores', node_name,
        inputs=[source],
        outputs=[(node.output[0], expected_out, None)],
        roles=['qkv'],
        metadata={
            'candidates': candidates, 'tokens': tokens, 'heads': heads,
            'head_dim': head_dim, 'scale_shift': scale_shift,
            'layer_class': 'LeWMQKScores', 'source_class': 'LeWMQKScores',
            'source_layer': node_name,
        },
        directives=directives,
    )