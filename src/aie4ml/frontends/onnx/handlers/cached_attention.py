"""Stateful cached attention: raw control integers never pass through QDQ."""
from ....aie_types import QuantIntent, RoundingMode, SaturationMode
from ..registry import onnx_handler
from ..utils import attr


@onnx_handler('LeWMCachedAttention')
def cached_attention(ctx, node, node_name, directives):
    if node.domain != 'lewm' or len(node.input) != 2 or len(node.output) != 1:
        raise ValueError('expected lewm::LeWMCachedAttention(QKV, control)')
    x, control = node.input
    if ctx.output_shape(x, node_name) != (4,3072) or ctx.output_shape(control,node_name) != (4,2):
        raise ValueError('expected QKV [4,3072] and control [4,2]')
    if ctx.output_shape(node.output[0],node_name) != (4,1024):
        raise ValueError('expected output [4,1024]')
    if control not in ctx.input_shapes or ctx.input_dtypes[control] != 6:
        raise ValueError('control must be a raw INT32 graph input')
    bias = tuple(int(v) for v in attr(node, 'bias_codes'))
    if len(bias) != 48 or any(abs(v) > 2**31-1-64*128*128 for v in bias):
        raise ValueError('expected 48 safe int32 bias codes at scale 2^-11')
    ctl = ctx.graph_input_tensor(control, (4,2), QuantIntent(32,0,True,RoundingMode.RND_CONV,SaturationMode.SAT))
    ctx.emit('cached_attention', node_name, inputs=[ctx.canonical_source(x,node_name), ctl],
             outputs=[(node.output[0],(4,1024),None)], roles=['qkv','control'],
             metadata={'bias_codes':bias, 'stateful':True, 'layer_class':'LeWMCachedAttention',
                       'source_class':'LeWMCachedAttention','source_layer':node_name}, directives=directives)
