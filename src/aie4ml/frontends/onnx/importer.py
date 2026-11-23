# Copyright 2025 D. Danopoulos, aie4ml
# SPDX-License-Identifier: Apache-2.0

"""ONNX -> aie4ml logical IR importer."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from ...ir import LogicalIR, TensorVar, set_input_roles
from ...ir.context import AIEBackendContext, ProjectConfig
from ...model import AIEModel
from ..common import create_context
from . import handlers  # noqa: F401 - registers all handlers
from .context import OnnxImportContext
from .registry import dispatch
from .shapes import build_shape_table
from .utils import (
    initializer_map,
    input_maps,
    require_onnx,
    resolve_project_name,
)
from .utils import (
    node_name as onnx_node_name,
)

from .handlers.elementwise import lower_dynamic_affine


def lower_onnx_model(
    model_or_path,
    config: Dict[str, Any],
    *,
    output_dir,
    project_name: Optional[str] = None,
    stamp: Optional[str] = None,
    custom_sources: Optional[Dict[str, str]] = None,
) -> AIEBackendContext:
    onnx, _helper, numpy_helper = require_onnx()

    if isinstance(model_or_path, (str, Path)):
        model_path = Path(model_or_path)
        model_proto = onnx.load(str(model_path))
    else:
        model_path = None
        model_proto = model_or_path
    graph_proto = model_proto.graph

    resolved_project_name = resolve_project_name(model_path, model_proto, project_name)
    aie_config = config.get('AIEConfig', {}) or {}
    backend = create_context(
        aie_config.get('Part') or config.get('Part'),
        aie_config,
        ProjectConfig(Path(output_dir), resolved_project_name, stamp, dict(custom_sources or {})),
    )
    graph: LogicalIR = backend.ir.logical

    initializers = initializer_map(graph_proto, numpy_helper)
    input_shapes, input_dtypes = input_maps(graph_proto, set(initializers))
    for name, shape in input_shapes.items():
        if not shape:
            raise ValueError(f'{name}: scalar inputs are not supported.')
        graph.add_tensor(TensorVar(name=name, shape=tuple(int(x) for x in shape), precision=None))
        graph.mark_graph_input(name)

    ctx = OnnxImportContext(
        backend,
        initializers=initializers,
        input_shapes=input_shapes,
        input_dtypes=input_dtypes,
        shape_of=build_shape_table(model_proto, initializers, input_shapes),
        layer_directives=dict(config.get('LayerDirectives', {}) or {}),
    )


    ''' remove, can't handle dynamic mul '''

    # for index, node in enumerate(graph_proto.node):
    #     name = onnx_node_name(node, index)
    #     dispatch(ctx, node, name, ctx.take_directives(name))

    ''' replace with this loop '''

    nodes = graph_proto.node
    index = 0

    while index < len(nodes):
        node = nodes[index]
        name = onnx_node_name(node, index)

        ''' this statement handles dynamic affine mul + add '''
        if node.op_type == 'Mul' and name.startswith('dynamic_affine_mul_'):
            identifier = name.removeprefix('dynamic_affine_mul_')
            expected_add_name = f'dynamic_affine_add_{identifier}'

            if not identifier or index + 1 >= len(nodes):
                raise ValueError(f'{name}: expected a following {expected_add_name} node.')

            add_node = nodes[index + 1]
            add_name = onnx_node_name(add_node, index + 1)
            if add_node.op_type != 'Add' or add_name != expected_add_name:
                raise ValueError(
                    f'{name}: expected {expected_add_name} immediately after this Mul; '
                    f'found {add_name} ({add_node.op_type}).'
                )

            if name in ctx.layer_directives:
                raise ValueError(
                    f'{name}: put LayerDirectives on {add_name}, '
                    'which names the fused AIE operation.'
                )

            if len(node.output) != 1:
                raise ValueError(f'{name}: expected exactly one Mul output.')
            product_name = node.output[0]

            # We are intentionally not materializing the Mul output as its own
            # AIE tensor, so no other node or graph output may use it.
            if any(out.name == product_name for out in graph_proto.output):
                raise ValueError(f'{name}: Mul output cannot also be a graph output.')
            if any(product_name in later.input for later in nodes[index + 2:]):
                raise ValueError(f'{name}: Mul output has another consumer.')

            lower_dynamic_affine(
                ctx, node, add_node, add_name, ctx.take_directives(add_name)
            )
            index += 2  # Both ONNX nodes became one AIE4ML logical node.
            continue

        dispatch(ctx, node, name, ctx.take_directives(name))
        index += 1

    _finalize(ctx, graph_proto)
    return backend


def _finalize(ctx: OnnxImportContext, graph_proto) -> None:
    graph = ctx.graph

    unused = sorted(set(ctx.layer_directives) - ctx.used_directives)
    if unused:
        raise ValueError('Unused LayerDirectives entries: ' + ', '.join(unused))

    for output in graph_proto.output:
        if output.name not in ctx.value_tensors:
            raise ValueError(f'Graph output {output.name}: expected a lowered semantic tensor.')
        ctx.canonical_source(output.name, f'graph output {output.name}')
        tensor = ctx.value_tensors[output.name]
        if output.name not in graph.tensors:
            graph.tensors.pop(tensor.name, None)
            tensor.name = output.name
            graph.tensors[output.name] = tensor
        graph.mark_graph_output(output.name)

    for node in graph.nodes:
        role_names = node.metadata.pop('input_roles', None)
        if role_names:
            set_input_roles(node, node.inputs, role_names)

    for target, source in ctx.precision_mirrors:
        tensor = graph.tensors.get(target)
        origin = graph.tensors.get(source)
        if tensor is not None and tensor.precision is None and origin is not None:
            tensor.precision = origin.precision

    for tensor in graph.tensors.values():
        if tensor.is_parameter:
            continue
        if tensor.precision is None:
            raise ValueError(f'{tensor.name}: missing quantization intent after ONNX QDQ lowering.')


def from_onnx(
    model_or_path,
    config: Dict[str, Any],
    *,
    output_dir,
    project_name: Optional[str] = None,
    stamp: Optional[str] = None,
    custom_sources: Optional[Dict[str, str]] = None,
) -> AIEModel:
    ctx = lower_onnx_model(
        model_or_path,
        config,
        output_dir=output_dir,
        project_name=project_name,
        stamp=stamp,
        custom_sources=custom_sources,
    )
    return AIEModel.from_context(ctx, source_model=model_or_path)
