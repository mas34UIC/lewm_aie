import numpy as np
from onnx import TensorProto, helper, numpy_helper

import aie4ml.onnx_ops as ops

from aie4ml.onnx_ops.ln_onnx import build_layernorm_onnx
from aie4ml.onnx_ops.dynamic_affine_onnx import build_dynamic_affine_onnx


def build_dynamic_ln_onnx(nodes: list, 
                     initializers: list, 
                     inputs: dict, 
                     affine_scales: dict, 
                     ln_scale: float, 
                     ln_input: str, 
                     dst: str, 
                     prefix_ln: str,
                     cols: int,
                     ):

    ln_out = build_layernorm_onnx(nodes, 
                                   initializers, 
                                   scale=ln_scale, 
                                   ln_input=ln_input, 
                                   prefix_ln=prefix_ln,
                                   cols=cols)

    build_dynamic_affine_onnx(
        nodes, 
        initializers,
        inputs={"X": ln_out, "G_q": inputs["G_q"], "B_q": inputs["B_q"]},
        scales=affine_scales,
        prefix_affine=f"{prefix_ln}_affine",
        dst=dst,
    )
