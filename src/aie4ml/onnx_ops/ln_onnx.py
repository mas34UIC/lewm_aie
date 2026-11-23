import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aie4ml.onnx_ops.quantize import qdq

EPS = 2.0**-8

def build_layernorm_onnx(nodes: list, 
                         initializers: list, 
                         scale: float, 
                         ln_input: str, 
                         prefix_ln: str,
                         cols: int,
                         ):
    # add LN constant gamma=1 and beta=0
    initializers.extend([numpy_helper.from_array(np.ones(cols).astype(np.float32), name=f"W_{prefix_ln}"),
                         numpy_helper.from_array(np.zeros(cols).astype(np.float32), name=f"B_{prefix_ln}"),
                         ])

    y_float = f"Y_{prefix_ln}_float"
    y_out = f"Y_{prefix_ln}_dq"

    nodes.append(helper.make_node(
        "LayerNormalization", 
        inputs=[ln_input, f"W_{prefix_ln}", f"B_{prefix_ln}"], 
        outputs=[y_float],
        epsilon=EPS, 
        name=prefix_ln
        ))

    qdq(nodes, initializers, scale, src=y_float, dst=y_out, prefix=f"y_{prefix_ln}")

    return y_out