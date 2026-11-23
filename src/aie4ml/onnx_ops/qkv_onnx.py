import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aie4ml.onnx_ops.quantize import dq, qdq

def build_qkv_onnx(nodes: list,
                   initializers: list,
                   w_out_in: np.ndarray,
                   w_exp: int,
                   y_exp: int,
                   src: str,
                   dst: str,
                   prefix: str,
                   ):
    ''' Append weight DQ → MatMul → output Q/DQ; return the output name. '''

    if w_out_in.dtype != np.int8:
        raise ValueError("w_out_in must contain quantized int8 weights")

    w_scale = 2.0 ** w_exp
    y_scale = 2.0 ** y_exp

    # PyTorch stores [output,input], while ONNX MatMul consumes [input,output].
    w_in_out = np.ascontiguousarray(w_out_in.T)

    W_q = f'{prefix}_w_q'
    W = f"{prefix}_w_dq"
    Y_float = f"{prefix}_y_float"

    # add quantized weights to init
    initializers.append(numpy_helper.from_array(w_in_out, name=W_q))

    # add nodes
    dq(nodes, initializers, scale=w_scale, src=W_q, dst=W, prefix=f"{prefix}_w")

    nodes.append(helper.make_node('MatMul', [src, W], [Y_float], name=f'qkv_{prefix}'))

    qdq(nodes, initializers, scale=y_scale, src=Y_float, dst=dst, prefix=f'{prefix}_y')