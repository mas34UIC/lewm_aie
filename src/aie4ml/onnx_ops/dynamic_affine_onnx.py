import numpy as np
from onnx import TensorProto, helper, numpy_helper

from aie4ml.onnx_ops.quantize import dq, qdq

def build_dynamic_affine_onnx(nodes: list, 
                              initializers: list, 
                              inputs: dict, 
                              scales: dict, 
                              prefix_affine: str, 
                              dst: str):

    x = inputs["X"]  # Already produced by LayerNorm's Q→DQ pair.

    g = f"G_{prefix_affine}"
    b = f"B_{prefix_affine}"
    product = f"Product_{prefix_affine}"
    y_float = f"Y_{prefix_affine}_float"

    dq(nodes, initializers, scales["g_scale"], inputs["G_q"], g, f"{prefix_affine}_G")
    dq(nodes, initializers, scales["b_scale"], inputs["B_q"], b, f"{prefix_affine}_B")

    nodes.extend([helper.make_node('Mul', [x, g], [product], name=f'dynamic_affine_mul_{prefix_affine}'),
                  helper.make_node('Add', [product, b], [y_float], name=f'dynamic_affine_add_{prefix_affine}'),
                  ])

    qdq(nodes, initializers, scales['y_scale'], src=y_float, dst=dst, prefix=f"{prefix_affine}_Y")