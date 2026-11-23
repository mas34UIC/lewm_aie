"""Materialize feature-sharded QKV as complete four-row partitions.

The memory tile gathers Dense's feature shards into each full-row input port.
Each kernel copies one contiguous four-row buffer to an equally shaped output
port. Downstream QK and P@V then select individual complete rows from those
ports; the memtile can split its output readers without splitting any row.
"""

from __future__ import annotations

from typing import ClassVar

from ....errors import ConfigRefused
from ....ir.graph import OpNode, input_tensor_for_role
from ...base import BufferLocation, OpImplVariant, PING_PONG_BANKS, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import ParallelismConfig, build_tensor_view, describe_partition_staging
from ...utils.precision import resolve_exact_storage_dtype
from .config import QKVRepackConfig


@register_variant
class QKVRepackOpImplVariant(OpImplVariant):
    variant_id = 'qkv_repack.i8.rows4.v1'
    op_type = 'qkv_repack'
    graph_header = 'qkv_repack_graph.h'
    graph_name = 'qkv_repack_graph'
    param_template = 'qkv_repack'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})

    def matches(self, _node, device, _directives) -> bool:
        return device.generation == 'AIE-ML'

    def resolve(self, node: OpNode, device, directives, _input_contracts) -> QKVRepackConfig:
        x = input_tensor_for_role(node, 'input')
        rows, cols = (int(v) for v in x.shape)
        rows_per_port = 4
        ports = rows // rows_per_port
        parallel = dict(directives.get('parallelism') or {})
        if (parallel.get('contract', 'outer') != 'outer'
                or int(parallel.get('cas_length', 1)) != 1
                or (parallel.get('cas_num') is not None and int(parallel['cas_num']) != ports)):
            raise ConfigRefused(f'{node.name}: repack needs cas_num={ports}, cas_length=1, contract="outer".')
        if ports > int(device.rows) - int(device.row_start):
            raise ConfigRefused(f'{node.name}: {ports} row-copy kernels exceed the available AIE rows.')
        if rows_per_port * cols > int(device.bank_mem_bytes):
            raise ConfigRefused(f'{node.name}: four complete rows exceed one 16-KiB buffer bank.')

        # A linear row tile is intentional: Dense publishes microtiled feature
        # shards, but QK and P@V address complete token rows independently.
        views = {
            tensor.name: build_tensor_view(
                node, tensor, 'inputs' if tensor is x else 'outputs',
                full_inner=cols, tile_inner=cols, tile_inner_raw=cols,
                full_outer=rows, tile_outer=rows_per_port, tile_outer_raw=rows_per_port,
            ) for tensor in (x, node.outputs[0])
        }
        precision = resolve_exact_storage_dtype(x.precision, namespace='input', layer_name=node.name)
        return QKVRepackConfig(
            precision={'input': precision, 'output': precision},
            parallelism=ParallelismConfig(cas_num=ports, contract='outer'),
            io_views=views, rows_per_port=rows_per_port, cols=cols,
            alternating_horizontal=device.alternating_horizontal,
        )

    def work(self, _node, config: QKVRepackConfig) -> int:
        return config.rows_per_port * config.cols

    def kernel_params(self, _node, config: QKVRepackConfig):
        return {field: getattr(config, field) for field in config.__dataclass_fields__}

    def describe_input_staging(self, _node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'read', 'outer')

    def describe_output_staging(self, _node, config, tensor_name, port):
        return describe_partition_staging(config.io_views[tensor_name], port, 'write', 'outer')

    def output_staging_contract(self, _node, _config, _tensor_name):
        return 'outer'

    def buffer_locations(self, _node, config: QKVRepackConfig, anchor_row: int):
        locations = []
        for p in range(config.parallelism.cas_num):
            flow = row_flow(config.alternating_horizontal, anchor_row + p, 1)
            locations.extend((
                BufferLocation('in1', p, flow.input_col, p, PING_PONG_BANKS, reader=(0, p)),
                BufferLocation('out1', p, flow.output_col, p, PING_PONG_BANKS),
            ))
        return tuple(locations)

    def build_ports(self, node: OpNode, config: QKVRepackConfig) -> PortMap:
        x = input_tensor_for_role(node, 'input')
        n = int(config.parallelism.cas_num)
        return PortMap(
            inputs={x.name: PortBinding('in1', n, endpoints=kernel_endpoints(n, 'in[0]'))},
            outputs={node.outputs[0].name: PortBinding('out1', n, endpoints=kernel_endpoints(n, 'out[0]'))},
        )