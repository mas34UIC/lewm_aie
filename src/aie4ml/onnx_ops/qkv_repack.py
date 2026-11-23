"""Append an explicit physical QKV retiler to a LeWM AIE ONNX graph."""

from __future__ import annotations

from onnx import TensorProto, helper


def build_qkv_repack_onnx(
    nodes: list, value_infos: list, *, src: str, dst: str,
    prefix: str, candidates: int, tokens: int = 3,
    heads: int = 16, head_dim: int = 64,
) -> str:
    """Return a float ONNX QDQ view with the same int8 codes as `src`.

    `src` must already be the float view of an int8 QDQ tensor. Use the returned
    value as *both* QK's and P@V's QKV input. No additional Q/DQ is necessary.
    The model must import custom opset `lewm:1`.
    """
    rows, cols = candidates * tokens, 3 * heads * head_dim
    if rows < 1 or rows % 4 or cols % 64:
        raise ValueError('repack requires rows divisible by four and columns divisible by 64.')
    nodes.append(helper.make_node('LeWMQKVRepack', [src], [dst],
                                  name=f'{prefix}_repack', domain='lewm'))
    value_infos.append(helper.make_tensor_value_info(dst, TensorProto.FLOAT, [rows, cols]))
    return dst