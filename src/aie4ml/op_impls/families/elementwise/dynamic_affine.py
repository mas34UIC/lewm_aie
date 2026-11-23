"""Signed-INT8 three-input dynamic affine: Y = X * gain + shift.

Install this file as ``aie4ml/op_impls/families/elementwise/dynamic_affine.py``.
It expects the DynamicAffineConfig from elementwise/config.py and the
``x``, ``gain``, ``shift`` roles from the ONNX lowering. Import the variant from
elementwise/__init__.py only after creating the matching
``templates/firmware/variants/dynamic_affine/parameters.h.jinja``: the
@register_variant decorator checks that the parameter template exists.

The companion ADF graph/kernel and parameter template will be added next.
This module describes their ports, layout, bank placement and arithmetic
parameters; on its own it cannot compile an AIE project.
"""

from __future__ import annotations

import dataclasses
import math
from typing import ClassVar

from ....ir.graph import OpNode, input_tensor_for_role
from ...base import (
    KERNEL_BANKS,
    PING_PONG_BANKS,
    STACK_BANK_RESERVED_BYTES,
    BufferLocation,
    OpImplVariant,
    row_flow,
)
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import (
    ParallelismConfig,
    align_up,
    build_io_views,
    describe_partition_staging,
    find_tile_split,
)
from ...utils.io import view_shape
from ...utils.precision import (
    aie_rounding_token,
    infer_accumulator_tag,
    resolve_exact_storage_dtype,
    storage_bytes_for_spec,
)
from .add import _adopted_contract
from .common import elementwise_vec_size
from .config import DynamicAffineConfig


@register_variant
class DynamicAffineOpImplVariant(OpImplVariant):
    """One vector kernel per row partition; three runtime buffers, one output.

    The kernel must perform ``x_q * gain_q + (shift_q << bias_shift)`` in
    ``accumulator_tag`` and round/saturate once using ``output_shift``.
    Dynamic modulation data travels through regular buffer ports, never RTPs.
    """

    variant_id = 'dynamic_affine.i8.v1'
    op_type = 'dynamic_affine'
    graph_header = 'dynamic_affine_graph.h'
    graph_name = 'dynamic_affine_graph'
    param_template = 'dynamic_affine'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})

    def matches(self, _node: OpNode, device, _directives) -> bool:
        # The initial implementation targets the VEK280's AIE-ML generation.
        return device.generation == 'AIE-ML'

    def resolve(self, node: OpNode, device, directives, input_contracts) -> DynamicAffineConfig:
        parallel_cfg = dict(directives.get('parallelism') or {})
        if parallel_cfg.get('contract', 'outer') != 'outer':
            raise ValueError(f'{node.name}: first dynamic affine variant only partitions complete rows (outer).')
        if int(parallel_cfg.get('cas_length', 1)) != 1:
            raise ValueError(f'{node.name}: dynamic affine uses one kernel per row partition (cas_length=1).')

        x = input_tensor_for_role(node, 'x')
        gain = input_tensor_for_role(node, 'gain')
        shift = input_tensor_for_role(node, 'shift')
        result = node.outputs[0]
        tensors = (x, gain, shift, result)
        precision = {
            role: resolve_exact_storage_dtype(tensor.precision, namespace=role, layer_name=node.name)
            for role, tensor in zip(('x', 'gain', 'shift', 'output'), tensors)
        }
        elem_bytes = storage_bytes_for_spec(precision['x'])
        vec_size = elementwise_vec_size(precision['x'], device)
        rows, cols = (int(d) for d in view_shape(node, x, 'inputs'))

        # Gain and shift both have ping/pong buffers in the core tile's
        # KERNEL_BANKS. Conservatively allow two whole buffers per bank, with
        # room left for the stack in STACK_BANK. A placement or DMA conflict
        # must still be diagnosed by the subsequent AIE pipeline/compiler.
        room = int(device.bank_mem_bytes) - STACK_BANK_RESERVED_BYTES
        if room <= 0:
            raise ValueError(f'{node.name}: no room for dynamic affine input buffers.')
        max_tile_bytes = room // 2
        if max_tile_bytes < vec_size * elem_bytes:
            raise ValueError(f'{node.name}: bank is too small for one vector of two runtime inputs.')

        # The Add variant's layout-adoption helper can retain a compatible
        # producer's microtiled output. It requires identity axis order and a
        # single full tile per port, so elementwise input/output vectors agree.
        adopted = _adopted_contract(node, input_contracts, max_tile_bytes // elem_bytes)
        if adopted is not None and adopted.contract != 'outer':
            adopted = None
        if adopted is not None and parallel_cfg.get('cas_num') is not None:
            if int(parallel_cfg['cas_num']) != len(adopted.port_staging):
                adopted = None

        if adopted is not None:
            cas_num = len(adopted.port_staging)
            io_views = {tensor.name: adopted.view for tensor in tensors}
        else:
            # Whole rows, rounded up to a complete vector. At width 192 this
            # does not add padding: 192 is a multiple of 64 INT8 lanes.
            full_inner = align_up(cols, vec_size)
            cas_num, tile_rows = find_tile_split(
                partition_size=rows,
                max_rows=max(1, int(device.rows) - int(device.row_start)),
                bank_bytes=max_tile_bytes,
                tile_bytes_fn=lambda height: height * full_inner * elem_bytes,
                parallel_cfg=parallel_cfg,
                input_contracts=input_contracts,
                primary_tensor_name=x.name,
                contract='outer',
            )
            io_views = build_io_views(
                node,
                list(node.inputs),
                list(node.outputs),
                full_inner=full_inner,
                full_outer=rows,
                tile_inner=full_inner,
                tile_outer=tile_rows,
                tile_inner_raw=cols,
                tile_outer_raw=tile_rows,
            )

        product_frac = int(x.precision.frac) + int(gain.precision.frac)
        bias_shift = product_frac - int(shift.precision.frac)
        output_shift = product_frac - int(result.precision.frac)

        return DynamicAffineConfig(
            precision=precision,
            parallelism=ParallelismConfig(cas_num=int(cas_num), contract='outer'),
            vec_size=int(vec_size),
            io_views=io_views,
            bias_shift=bias_shift,
            output_shift=output_shift,
            accumulator_tag=infer_accumulator_tag(device, precision['x'], precision['gain']),
            rounding_mode=aie_rounding_token(precision['output']),
            alternating_horizontal=device.alternating_horizontal,
            adopted_staging=None if adopted is None else adopted.port_staging,
            microtile=io_views[x.name].microtile,
        )

    def validate_config(self, node: OpNode, config: DynamicAffineConfig, _device) -> None:
        x = input_tensor_for_role(node, 'x')
        elements = math.prod(config.io_views[x.name].tile)
        if elements % config.vec_size:
            raise ValueError(
                f'{node.name}: {elements} elements per tile is not divisible by '
                f'{config.vec_size} elements per vector.'
            )
        if config.bias_shift < 0 or config.output_shift < 0:
            raise ValueError(f'{node.name}: dynamic affine does not implement negative shifts.')

    def kernel_params(self, node: OpNode, config: DynamicAffineConfig):
        x = input_tensor_for_role(node, 'x')
        params = {field: getattr(config, field) for field in config.__dataclass_fields__}
        params['tile_elements'] = int(math.prod(config.io_views[x.name].tile))
        return params

    def describe_input_staging(self, _node, config, tensor_name, port):
        if config.adopted_staging is not None:
            staging = config.adopted_staging[int(port)]
            return dataclasses.replace(staging, access='read', boundary_dimension=staging.io_boundary_dimension)
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', 'outer')

    def describe_output_staging(self, _node, config, tensor_name, port):
        if config.adopted_staging is not None:
            return config.adopted_staging[int(port)]
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', 'outer')

    def output_staging_contract(self, _node, _config, _tensor_name: str):
        return 'outer'

    def buffer_locations(self, _node: OpNode, config: DynamicAffineConfig, anchor_row: int):
        locations = []
        for row in range(int(config.parallelism.cas_num)):
            flow = row_flow(config.alternating_horizontal, int(anchor_row) + row, 1)
            locations.extend((
                BufferLocation('in1', row, flow.input_col, row, PING_PONG_BANKS, reader=(0, row)),
                BufferLocation('in2', row, 0, row, KERNEL_BANKS, reader=(0, row)),
                BufferLocation('in3', row, 0, row, KERNEL_BANKS, reader=(0, row)),
                BufferLocation('out1', row, flow.output_col, row, PING_PONG_BANKS),
            ))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: DynamicAffineConfig):
        count = int(config.parallelism.cas_num)
        x = input_tensor_for_role(node, 'x')
        gain = input_tensor_for_role(node, 'gain')
        shift = input_tensor_for_role(node, 'shift')
        result = node.outputs[0]
        return PortMap(
            inputs={
                x.name: PortBinding('in1', count, endpoints=kernel_endpoints(count, 'in[0]')),
                gain.name: PortBinding('in2', count, endpoints=kernel_endpoints(count, 'in[1]')),
                shift.name: PortBinding('in3', count, endpoints=kernel_endpoints(count, 'in[2]')),
            },
            outputs={result.name: PortBinding('out1', count, endpoints=kernel_endpoints(count, 'out[0]'))},
        )