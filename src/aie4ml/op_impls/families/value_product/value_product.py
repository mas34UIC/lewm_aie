"""LeWM P @ V: one kernel per candidate, with three QKV row ports.

The QKV ports match qk_scores' row-wise input contract. The probability
input is a single [head, query, key] row per candidate, and each output port
writes all three [head, channel] query rows of that candidate.
"""

from __future__ import annotations

from typing import ClassVar

from ....errors import ConfigRefused
from ....ir.graph import OpNode, input_tensor_for_role
from ...base import BufferLocation, OpImplVariant, PING_PONG_BANKS, STACK_BANK_RESERVED_BYTES, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import ParallelismConfig, build_tensor_view, describe_partition_staging
from ...utils.precision import resolve_exact_storage_dtype
from .config import ValueProductConfig


@register_variant
class ValueProductOpImplVariant(OpImplVariant):
    variant_id = 'value_product.i8.candidate.v1'
    op_type = 'value_product'
    graph_header = 'value_product_graph.h'
    graph_name = 'value_product_graph'
    param_template = 'value_product'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})

    def matches(self, _node, device, _directives) -> bool:
        return device.generation == 'AIE-ML'

    def resolve(self, node: OpNode, device, directives, _input_contracts) -> ValueProductConfig:
        qkv = input_tensor_for_role(node, 'qkv')
        probs = input_tensor_for_role(node, 'probabilities')
        out = node.outputs[0]
        c, t, h, d = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads', 'head_dim'))
        qkv_cols, probability_cols, output_cols = 3 * h * d, h * t * t, h * d

        parallel = dict(directives.get('parallelism') or {})
        if parallel.get('contract', 'outer') != 'outer' or int(parallel.get('cas_length', 1)) != 1:
            raise ConfigRefused(f'{node.name}: use one outer-partitioned kernel per candidate.')
        if parallel.get('cas_num') is not None and int(parallel['cas_num']) != c:
            raise ConfigRefused(f'{node.name}: cas_num must equal candidates={c}.')
        if c > int(device.rows) - int(device.row_start):
            raise ConfigRefused(f'{node.name}: {c} candidate kernels exceed available AIE rows.')
        bank = int(device.bank_mem_bytes)
        # Token 0 and the probability row arrive in the neighbouring memory
        # tile, leaving two local DMA channels for token 1 and token 2.
        if 2 * qkv_cols > bank - STACK_BANK_RESERVED_BYTES:
            raise ConfigRefused(f'{node.name}: a QKV row cannot share a bank with stack/system data.')
        if probability_cols > bank:
            raise ConfigRefused(f'{node.name}: probability row cannot fit its input bank.')
        if t * output_cols > bank:
            raise ConfigRefused(f'{node.name}: one candidate output does not fit one bank.')

        qkv_view = build_tensor_view(
            node, qkv, 'inputs', full_inner=qkv_cols, tile_inner=qkv_cols,
            tile_inner_raw=qkv_cols, full_outer=c * t, tile_outer=1, tile_outer_raw=1,
        )
        prob_view = build_tensor_view(
            node, probs, 'inputs', full_inner=probability_cols, tile_inner=probability_cols,
            tile_inner_raw=probability_cols, full_outer=c, tile_outer=1, tile_outer_raw=1,
        )
        out_view = build_tensor_view(
            node, out, 'outputs', full_inner=output_cols, tile_inner=output_cols,
            tile_inner_raw=output_cols, full_outer=c * t, tile_outer=t, tile_outer_raw=t,
        )
        shift = int(qkv.precision.frac) + int(probs.precision.frac) - int(out.precision.frac)
        return ValueProductConfig(
            precision={
                'qkv': resolve_exact_storage_dtype(qkv.precision, namespace='qkv', layer_name=node.name),
                'probabilities': resolve_exact_storage_dtype(
                    probs.precision, namespace='probabilities', layer_name=node.name),
                'output': resolve_exact_storage_dtype(out.precision, namespace='output', layer_name=node.name),
            },
            parallelism=ParallelismConfig(cas_num=c, contract='outer'),
            io_views={qkv.name: qkv_view, probs.name: prob_view, out.name: out_view},
            candidates=c, tokens=t, heads=h, head_dim=d,
            qkv_cols=qkv_cols, probability_cols=probability_cols,
            output_cols=output_cols, output_shift=shift,
            alternating_horizontal=device.alternating_horizontal,
        )

    def validate_config(self, node: OpNode, config: ValueProductConfig, _device) -> None:
        if not 0 <= config.output_shift <= 30:
            raise ValueError(f'{node.name}: output_shift={config.output_shift} must be in [0,30].')
        if (config.precision['qkv'].format, config.precision['probabilities'].format,
                config.precision['output'].format) != ('int8', 'uint8', 'int8'):
            raise ValueError(f'{node.name}: expected int8 QKV, uint8 probability and int8 output.')

    def work(self, _node: OpNode, config: ValueProductConfig) -> int:
        return config.heads * config.tokens**2 * config.head_dim

    def kernel_params(self, _node: OpNode, config: ValueProductConfig):
        return {field: getattr(config, field) for field in config.__dataclass_fields__}

    def describe_input_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', 'outer')

    def describe_output_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', 'outer')

    def output_staging_contract(self, _node, _config, _tensor_name):
        return 'outer'

    def buffer_locations(self, _node: OpNode, config: ValueProductConfig, anchor_row: int):
        locations = []
        for c in range(config.candidates):
            flow = row_flow(config.alternating_horizontal, anchor_row + c, 1)
            locations.extend((
                BufferLocation('in1', 3*c, flow.input_col, c,
                               PING_PONG_BANKS, reader=(0, c)),
                BufferLocation('in1', 3*c+1, 0, c, (1,), reader=(0, c)),
                BufferLocation('in1', 3*c+2, 0, c, (2,), reader=(0, c)),
                BufferLocation('in2', c, flow.input_col, c, (1,), reader=(0, c)),
                BufferLocation('out1', c, flow.output_col, c, PING_PONG_BANKS),
            ))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: ValueProductConfig) -> PortMap:
        c = config.candidates
        qkv = input_tensor_for_role(node, 'qkv')
        probs = input_tensor_for_role(node, 'probabilities')
        out = node.outputs[0]
        return PortMap(
            inputs={
                qkv.name: PortBinding(
                    'in1', 3*c,
                    endpoints=tuple((f'kk[{p // 3}].in[{p % 3}]',) for p in range(3*c)),
                ),
                probs.name: PortBinding('in2', c, endpoints=kernel_endpoints(c, 'in[3]')),
            },
            outputs={out.name: PortBinding('out1', c, endpoints=kernel_endpoints(c, 'out[0]'))},
        )