import numpy as np
from onnx import helper, TensorProto
from aie4ml.onnx_ops.conditional_block import GraphParts, DenseParams, add_dq, add_dense

ITERS = 10
SHAPE = (4, 32)


def seeds():
    # Poison later prerecorded inputs to prove that they do not drive decode.
    x = np.full((ITERS, *SHAPE), 101, dtype=np.int8)
    x[:3] = np.random.default_rng(1901).integers(-31, 32, (3, *SHAPE), dtype=np.int8)
    return x


def transform(x):
    # Signed cyclic permutation: exact, noncontracting and nonsaturating.
    y = np.roll(np.asarray(x, dtype=np.int16), 1, axis=-1)
    y[..., ::2] *= -1
    return np.clip(y, -128, 127).astype(np.int8)


def sequence(stimulus=None):
    stimulus = seeds() if stimulus is None else stimulus
    inputs, outputs = [], []
    for i in range(ITERS):
        x = stimulus[i] if i < 3 else outputs[-1]
        inputs.append(x.copy())
        outputs.append(transform(x))
    return np.asarray(inputs), np.asarray(outputs)


def graph():
    p = GraphParts([], [], [])
    weights = np.zeros((32, 32), dtype=np.int8)
    for j in range(32):
        weights[j, (j-1) % 32] = -64 if j % 2 == 0 else 64
    x = add_dq(p, 'x_q', -4, 'input')
    y = add_dense(p, x, DenseParams(weights, -6, None), 'transform', -4, x_exp=-4)
    g = helper.make_graph(p.nodes, 'feedback_dense',
        [helper.make_tensor_value_info('x_q', TensorProto.INT8, list(SHAPE))],
        [helper.make_tensor_value_info(y, TensorProto.FLOAT, list(SHAPE))], initializer=p.initializers)
    return helper.make_model(g, opset_imports=[helper.make_operatorsetid('', 17)], ir_version=9)
