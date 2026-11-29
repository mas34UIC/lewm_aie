from ..registry import onnx_handler
from ..utils import attr
from ....op_impls.families.cached_attention.modules import CONTRACTS, intent
@onnx_handler('LeWMCachedQK')
def handle(ctx,node,node_name,directives):
    ins,outs=CONTRACTS['cached_qk']
    if node.domain!='lewm' or len(node.input)!=len(ins) or len(node.output)!=len(outs): raise ValueError('invalid LeWMCachedQK interface')
    tensors=[]
    for i,(n,(cols,w,f,s)) in enumerate(zip(node.input,ins)):
        if ctx.output_shape(n,node_name)!=(4,cols): raise ValueError('invalid input shape')
        if 'cached_qk'=='cached_qk' and i==1:
            if n not in ctx.input_shapes or ctx.input_dtypes[n]!=6: raise ValueError('control must be raw INT32 graph input')
            t=ctx.graph_input_tensor(n,(4,cols),intent(w,f,s))
        else: t=ctx.canonical_source(n,node_name)
        tensors.append(t)
    metadata={'stateful':True,'layer_class':'LeWMCachedQK','source_class':'LeWMCachedQK','source_layer':node_name}
    if 'cached_qk'=='cached_qk':
        bias=tuple(int(v) for v in attr(node,'bias_codes'))
        if len(bias)!=48 or any(abs(v)>2**31-1-64*128*128 for v in bias): raise ValueError('unsafe bias')
        metadata['bias_codes']=bias
    prefix = attr(node, 'shared_prefix', 0)
    if prefix not in (0,1): raise ValueError('shared_prefix must be 0 or 1')
    metadata['shared_prefix'] = bool(prefix)
    outputs=[]
    for n,(cols,w,f,s) in zip(node.output,outs):
        if ctx.output_shape(n,node_name)!=(4,cols): raise ValueError('invalid output shape')
        outputs.append((n,(4,cols),intent(w,f,s) if w==32 else None))
    ctx.emit('cached_qk',node_name,inputs=tensors,outputs=outputs,roles=['qkv', 'control'],metadata=metadata,directives=directives)
