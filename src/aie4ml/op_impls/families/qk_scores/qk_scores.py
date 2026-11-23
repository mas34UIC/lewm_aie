"""One LeWM candidate per AIE kernel, three full QKV token rows per kernel.

Each 3072-byte row has a separate ADF input port. A whole candidate's 9216
bytes would not fit one memory bank. The three row ports also make candidate
boundaries explicit to the DMA staging and the kernel's indexing.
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
from .config import QKScoresConfig


@register_variant
class QKScoresOpImplVariant(OpImplVariant):
    variant_id = 'qk_scores.i8.candidate.v1'
    op_type = 'qk_scores'
    graph_header = 'qk_scores_graph.h'
    graph_name = 'qk_scores_graph'
    param_template = 'qk_scores'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})

    def matches(self, _node, device, _directives) -> bool:
        return device.generation == 'AIE-ML'

    def resolve(self, node: OpNode, device, directives, _input_contracts) -> QKScoresConfig:
        x = input_tensor_for_role(node, 'qkv')
        y = node.outputs[0]
        c, t, h, d = (int(node.metadata[n]) for n in ('candidates', 'tokens', 'heads', 'head_dim'))
        qkv_cols = 3 * h * d
        score_cols = h * t * t

        parallel = dict(directives.get('parallelism') or {})
        if parallel.get('contract', 'outer') != 'outer' or int(parallel.get('cas_length', 1)) != 1:
            raise ConfigRefused(f'{node.name}: first QK variant uses one outer-partitioned kernel per candidate.')
        if parallel.get('cas_num') is not None and int(parallel['cas_num']) != c:
            raise ConfigRefused(f'{node.name}: cas_num must equal candidates={c}.')
        if c > int(device.rows) - int(device.row_start):
            raise ConfigRefused(f'{node.name}: {c} candidate kernels exceed available AIE rows; split invocations.')
        if qkv_cols > int(device.bank_mem_bytes):
            raise ConfigRefused(f'{node.name}: one QKV token row ({qkv_cols} B) exceeds a memory bank.')
        # Each of ports 1 and 2 has two copies in a local bank beside the
        # stack or kernel resources. Port 0 and the result use adjacent banks.
        if 2 * qkv_cols > int(device.bank_mem_bytes) - STACK_BANK_RESERVED_BYTES:
            raise ConfigRefused(f'{node.name}: two QKV row buffers plus reserved space exceed a kernel bank.')
        if score_cols > int(device.bank_mem_bytes):
            raise ConfigRefused(f'{node.name}: score output cannot fit a memory bank.')

        x_view = build_tensor_view(
            node, x, 'inputs', full_inner=qkv_cols, tile_inner=qkv_cols,
            tile_inner_raw=qkv_cols, full_outer=c * t, tile_outer=1,
            tile_outer_raw=1,
        )
        y_view = build_tensor_view(
            node, y, 'outputs', full_inner=score_cols, tile_inner=score_cols,
            tile_inner_raw=score_cols, full_outer=c, tile_outer=1,
            tile_outer_raw=1,
        )
        # X real scale=2^-frac. Multiplying two codes and applying 1/8
        # gives fractional bits 2*x.frac+3 before output requantization.
        shift = 2 * int(x.precision.frac) + int(node.metadata['scale_shift']) - int(y.precision.frac)
        precision = {
            'qkv': resolve_exact_storage_dtype(x.precision, namespace='qkv', layer_name=node.name),
            'output': resolve_exact_storage_dtype(y.precision, namespace='output', layer_name=node.name),
        }
        return QKScoresConfig(
            precision=precision,
            parallelism=ParallelismConfig(cas_num=c, contract='outer'),
            io_views={x.name: x_view, y.name: y_view},
            candidates=c, tokens=t, heads=h, head_dim=d,
            qkv_cols=qkv_cols, score_cols=score_cols, output_shift=shift,
            alternating_horizontal=device.alternating_horizontal,
        )

    def validate_config(self, node: OpNode, config: QKScoresConfig, _device) -> None:
        if not 0 <= config.output_shift <= 30:
            raise ValueError(f'{node.name}: output_shift={config.output_shift} must be in [0, 30].')

    def work(self, _node: OpNode, config: QKScoresConfig) -> int:
        return config.heads * config.tokens * config.tokens * config.head_dim

    def kernel_params(self, _node: OpNode, config: QKScoresConfig):
        return {field: getattr(config, field) for field in config.__dataclass_fields__}

    def describe_input_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', 'outer')

    def describe_output_staging(self, node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', 'outer')

    def output_staging_contract(self, _node, _config, _tensor_name):
        return 'outer'

    def buffer_locations(self, _node: OpNode, config: QKScoresConfig, anchor_row: int):
        locations = []
        for candidate in range(config.candidates):
            flow = row_flow(config.alternating_horizontal, anchor_row + candidate, 1)
            # t0: adjacent ping/pong banks; t1/t2: independent local banks.
            # The bank-pinned t1/t2 buffers may be doubled by ADF: the
            # conservative 2*3072-byte budget above covers either choice.
            locations.extend((
                BufferLocation('in1', 3 * candidate, flow.input_col, candidate,
                               PING_PONG_BANKS, reader=(0, candidate)),
                BufferLocation('in1', 3 * candidate + 1, 0, candidate, (1,), reader=(0, candidate)),
                BufferLocation('in1', 3 * candidate + 2, 0, candidate, (2,), reader=(0, candidate)),
                BufferLocation('out1', candidate, flow.output_col, candidate, PING_PONG_BANKS),
            ))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: QKScoresConfig) -> PortMap:
        c = config.candidates
        x = input_tensor_for_role(node, 'qkv')
        return PortMap(
            inputs={x.name: PortBinding(
                'in1', 3 * c,
                endpoints=tuple((f'kk[{p // 3}].in[{p % 3}]',) for p in range(3 * c)),
            )},
            outputs={node.outputs[0].name: PortBinding('out1', c, endpoints=kernel_endpoints(c, 'out[0]'))},
        )