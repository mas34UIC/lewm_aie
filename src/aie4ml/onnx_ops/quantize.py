import numpy as np
from onnx import TensorProto, helper, numpy_helper

def qdq(nodes: list, 
        initializers: list, 
        scale: float, 
        src: str, 
        dst: str, 
        prefix: str) -> None:
    """Append the Q->DQ pair that pins `src`'s quantization intent, producing `dst`."""
    initializers.append(numpy_helper.from_array(np.asarray(scale, dtype=np.float32), name=f'{prefix}_scale'))
    initializers.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=f'{prefix}_zp'))
    q = f'{prefix}_q'
    nodes.append(helper.make_node('QuantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [q], name=q))
    nodes.append(
        helper.make_node('DequantizeLinear', [q, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )

def dq(nodes: list, 
       initializers: list, 
       scale: float, 
       src: str, 
       dst: str, 
       prefix: str) -> None:
    """Append the DQ that lifts an int8 input into the float domain the ops declare."""
    initializers.append(numpy_helper.from_array(np.asarray(scale, dtype=np.float32), name=f'{prefix}_scale'))
    initializers.append(numpy_helper.from_array(np.array(0, dtype=np.int8), name=f'{prefix}_zp'))
    nodes.append(
        helper.make_node('DequantizeLinear', [src, f'{prefix}_scale', f'{prefix}_zp'], [dst], name=f'{prefix}_dq')
    )