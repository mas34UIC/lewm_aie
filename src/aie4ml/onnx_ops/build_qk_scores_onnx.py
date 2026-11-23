import numpy as np
from onnx import helper, numpy_helper


def build_qk_scores_onnx(
    nodes: list,
    initializers: list,
    *,
    src: str,          # qkv_out: [candidates * tokens, 3 * heads * head_dim]
    dst: str,          # scores:  [candidates, heads, tokens, tokens]
    prefix: str,
    candidates: int = 4,
    tokens: int = 3,
    heads: int = 16,
    head_dim: int = 64,
) -> tuple[str, str]:
    """Append the standard ONNX QKV split and batched Q @ K.T.

    Rows of src must be ordered candidate-major:
        row = candidate * tokens + token
    Features must be ordered [all Q heads, all K heads, all V heads].
    Returns (scores_name, v_heads_name).
    """
    if min(candidates, tokens, heads, head_dim) <= 0:
        raise ValueError("All QK dimensions must be positive")

    chunk_width = heads * head_dim  # 1024
    split_name = f"{prefix}_split_sizes"
    shape_name = f"{prefix}_head_shape"

    initializers.append(numpy_helper.from_array(
        np.array([chunk_width] * 3, dtype=np.int64),
        name=split_name,
    ))
    initializers.append(numpy_helper.from_array(
        np.array([candidates, tokens, heads, head_dim], dtype=np.int64),
        name=shape_name,
    ))

    q_flat, k_flat, v_flat = (
        f"{prefix}_{part}_flat" for part in ("q", "k", "v")
    )
    nodes.append(helper.make_node(
        "Split",
        [src, split_name],
        [q_flat, k_flat, v_flat],
        axis=1,
        name=f"{prefix}_split_qkv",
    ))

    q_reshaped = f"{prefix}_q_reshaped"
    k_reshaped = f"{prefix}_k_reshaped"
    v_reshaped = f"{prefix}_v_reshaped"
    for flat, reshaped, part in (
        (q_flat, q_reshaped, "q"),
        (k_flat, k_reshaped, "k"),
        (v_flat, v_reshaped, "v"),
    ):
        nodes.append(helper.make_node(
            "Reshape",
            [flat, shape_name],
            [reshaped],
            name=f"{prefix}_reshape_{part}",
        ))

    q_heads = f"{prefix}_q_heads"      # [C, H, T, 64]
    k_transposed = f"{prefix}_k_t"    # [C, H, 64, T]
    v_heads = f"{prefix}_v_heads"      # [C, H, T, 64]

    nodes.extend([
        helper.make_node(
            "Transpose", [q_reshaped], [q_heads],
            perm=[0, 2, 1, 3], name=f"{prefix}_transpose_q",
        ),
        helper.make_node(
            "Transpose", [k_reshaped], [k_transposed],
            perm=[0, 2, 3, 1], name=f"{prefix}_transpose_k",
        ),
        helper.make_node(
            "Transpose", [v_reshaped], [v_heads],
            perm=[0, 2, 1, 3], name=f"{prefix}_transpose_v",
        ),
        helper.make_node(
            "MatMul", [q_heads, k_transposed], [dst],
            name=f"{prefix}_qk_matmul",
        ),
    ])

    return dst, v_heads