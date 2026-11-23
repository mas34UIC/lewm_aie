import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
from pathlib import Path

from aie4ml.frontends.onnx import from_onnx

def build_onnx_model(name: str, 
                     nodes, 
                     inputs, 
                     outputs, 
                     initializers,
                     value_infos, 
                     opset: int = 17):
    """A checked model from built nodes. `inputs`/`outputs` are (name, dtype, shape) triples."""

    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, t, s) for n, t, s in outputs],
        initializer=initializers,
        value_info=value_infos,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_operatorsetid('', opset), helper.make_operatorsetid('lewm', 1)], ir_version=9)
    onnx.checker.check_model(model)
    return model

def build_aie_model(onnx_model, 
                    AIEConfig: dict,
                    directives: dict, 
                    dir: str):
    ''' build aie model from onnx '''
    
    DEFAULT_PART = 'xilinx_vek280_base'

    aie_model = from_onnx(
        onnx_model,
        {'Part': DEFAULT_PART, 
        "AIEConfig": AIEConfig,
         'LayerDirectives': directives,
        },
        output_dir=dir,
        project_name=dir,
    )

    return aie_model

def code_print_helper(msg, y_out, ref_out):
    ''' compare output codes '''
    delta = y_out.astype(np.int16) - ref_out.astype(np.int16)
    values, counts = np.unique(delta, return_counts=True)
    print("\n", "-"*10, msg, "-"*10, "\n")
    print("max code difference:", np.max(np.abs(delta)))
    print("mismatched values:", np.count_nonzero(delta), "/", delta.size)
    print("code differences:", dict(zip(values.tolist(), counts.tolist())))
    print("\n", "-"*40, "\n")

def load_export_qkv(path: Path,
                    weight_name: str,
                    output_width: int,
                    input_width: int,
                    ) -> tuple[np.ndarray, int]:
    ''' load pt int8 qkv weights and scales '''
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if payload.get('format') != 'lewm_int8_pow2_weights_v1':
        raise ValueError('Expected the INT8 export made by scalar_quant.py.')
    entry = payload['weights'][weight_name]
    q = entry['q']
    exponent = int(entry['scale_exp2'])
    if q.dtype != torch.int8 or tuple(q.shape) != (output_width, input_width):
        raise ValueError(f'Expected INT8 QKV weights [{output_width},{input_width}], got {q.dtype}, {tuple(q.shape)}')
    if float(entry['scale']) != 2.0 ** exponent:
        raise ValueError('Saved weight scale does not match scale_exp2.')
    return q.cpu().contiguous().numpy(), exponent