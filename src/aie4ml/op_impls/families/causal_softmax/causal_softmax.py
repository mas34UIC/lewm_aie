"""One 16-head, three-token causal softmax kernel per candidate."""

from __future__ import annotations

import math
from typing import ClassVar

from ....errors import ConfigRefused
from ....ir.graph import OpNode, input_tensor_for_role
from ...base import BufferLocation, OpImplVariant, PING_PONG_BANKS, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import ParallelismConfig, build_tensor_view, describe_partition_staging
from ...utils.precision import resolve_exact_storage_dtype
from .config import CausalSoftmaxConfig


@register_variant
class CausalSoftmaxOpImplVariant(OpImplVariant):
    variant_id = 'causal_softmax.i8.candidate.v1'
    op_type = 'causal_softmax'
    graph_header = 'causal_softmax_graph.h'
    graph_name = 'causal_softmax_graph'
    param_template = 'causal_softmax'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})

    def matches(self, _node, device, _directives) -> bool:
        return device.generation == 'AIE-ML'

    def resolve(self, node: OpNode, device, directives, _input_contracts) -> CausalSoftmaxConfig:
        x = input_tensor_for_role(node, 'scores')
        y = node.outputs[0]
        c, t, h = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads'))
        cols = h * t * t
        parallel = dict(directives.get('parallelism') or {})
        if parallel.get('contract', 'outer') != 'outer' or int(parallel.get('cas_length', 1)) != 1:
            raise ConfigRefused(f'{node.name}: use one outer-partitioned kernel per candidate.')
        if parallel.get('cas_num') is not None and int(parallel['cas_num']) != c:
            raise ConfigRefused(f'{node.name}: cas_num must equal candidates={c}.')
        if c > int(device.rows) - int(device.row_start):
            raise ConfigRefused(f'{node.name}: {c} kernels exceed available AIE rows; split invocations.')
        if 2 * cols > int(device.bank_mem_bytes):
            raise ConfigRefused(f'{node.name}: score/probability ping-pong buffers exceed one bank each.')
        score_frac = int(x.precision.frac)
        if not 0 <= score_frac <= 30:
            raise ConfigRefused(f'{node.name}: input score fractional bits must be in [0,30].')

        # uint16 Q15 exponentials: exp(0) is 32768, which does not fit signed int16.
        # The maximum gap between two signed int8 score codes is 255.
        scale = math.ldexp(1.0, -score_frac)
        exp_lut = tuple(round(32768.0 * math.exp(-gap * scale)) for gap in range(256))
        x_view = build_tensor_view(
            node, x, 'inputs', full_inner=cols, tile_inner=cols,
            tile_inner_raw=cols, full_outer=c, tile_outer=1, tile_outer_raw=1,
        )
        y_view = build_tensor_view(
            node, y, 'outputs', full_inner=cols, tile_inner=cols,
            tile_inner_raw=cols, full_outer=c, tile_outer=1, tile_outer_raw=1,
        )
        return CausalSoftmaxConfig(
            precision={
                'scores': resolve_exact_storage_dtype(x.precision, namespace='scores', layer_name=node.name),
                'output': resolve_exact_storage_dtype(y.precision, namespace='output', layer_name=node.name),
            },
            parallelism=ParallelismConfig(cas_num=c, contract='outer'),
            io_views={x.name: x_view, y.name: y_view},
            candidates=c, tokens=t, heads=h, cols=cols, score_frac=score_frac,
            exp_lut=exp_lut, alternating_horizontal=device.alternating_horizontal,
        )

    def validate_config(self, node: OpNode, config: CausalSoftmaxConfig, _device) -> None:
        if config.precision['scores'].format != 'int8' or config.precision['output'].format != 'uint8':
            raise ValueError(f'{node.name}: expected int8 input and uint8 output.')

    def work(self, _node: OpNode, config: CausalSoftmaxConfig) -> int:
        # Six valid probabilities per head; division dominates this first scalar kernel.
        return config.heads * 6 * 64

    def kernel_params(self, _node: OpNode, config: CausalSoftmaxConfig):
        return {field: getattr(config, field) for field in config.__dataclass_fields__}

    def describe_input_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', 'outer')

    def describe_output_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', 'outer')

    def output_staging_contract(self, _node, _config, _tensor_name):
        return 'outer'

    def buffer_locations(self, _node: OpNode, config: CausalSoftmaxConfig, anchor_row: int):
        locations = []
        for c in range(config.candidates):
            flow = row_flow(config.alternating_horizontal, anchor_row + c, 1)
            locations.extend((
                BufferLocation('in1', c, flow.input_col, c, PING_PONG_BANKS, reader=(0, c)),
                BufferLocation('out1', c, flow.output_col, c, PING_PONG_BANKS),
            ))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: CausalSoftmaxConfig) -> PortMap:
        c = config.candidates
        x = input_tensor_for_role(node, 'scores')
        return PortMap(
            inputs={x.name: PortBinding('in1', c, endpoints=kernel_endpoints(c, 'in[0]'))},
            outputs={node.outputs[0].name: PortBinding('out1', c, endpoints=kernel_endpoints(c, 'out[0]'))},
        )