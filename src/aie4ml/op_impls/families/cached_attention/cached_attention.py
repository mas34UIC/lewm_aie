from dataclasses import dataclass
import math
from typing import ClassVar
from ....errors import ConfigRefused
from ...base import BufferLocation, OpImplVariant, PING_PONG_BANKS, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...registry import register_variant
from ...utils import ParallelismConfig, build_tensor_view, describe_partition_staging
from ...utils.precision import resolve_exact_storage_dtype

@dataclass(frozen=True)
class CachedAttentionConfig:
    precision: dict
    parallelism: object
    io_views: dict
    bias_codes: tuple
    exp_lut: tuple
    alternating_horizontal: bool
    cache_bytes_per_kernel: int = 8192

@register_variant
class CachedAttentionOpImplVariant(OpImplVariant):
    variant_id = 'cached_attention.i8.groups2.v1'
    op_type = 'cached_attention'
    graph_header = 'cached_attention_graph.h'
    graph_name = 'cached_attention_graph'
    param_template = 'cached_attention'
    plevel = 10
    supported_directives: ClassVar[frozenset] = frozenset({'parallelism'})
    def matches(self,node,device,directives):
        return device.generation == 'AIE-ML'
    def resolve(self,node,device,directives,input_contracts):
        p = directives.get('parallelism') or {}
        if p.get('cas_num',4)!=4 or p.get('cas_length',1)!=1 or p.get('contract','outer')!='outer':
            raise ConfigRefused('cached attention requires four lane kernels, outer partition')
        if device.rows-device.row_start < 4 or device.bank_mem_bytes < 8192:
            raise ConfigRefused('cached attention requires four rows and an 8 KiB cache bank per lane')
        tensors = (*node.inputs,*node.outputs)
        views = {t.name: build_tensor_view(node,t,'inputs' if i<2 else 'outputs',
                    full_inner=t.shape[1],tile_inner=t.shape[1],tile_inner_raw=t.shape[1],
                    full_outer=4,tile_outer=1,tile_outer_raw=1) for i,t in enumerate(tensors)}
        return CachedAttentionConfig(
            {role:resolve_exact_storage_dtype(t.precision,namespace=role,layer_name=node.name)
             for role,t in zip(('qkv','control','output'),tensors)},
            ParallelismConfig(cas_num=4,contract='outer'),views,tuple(node.metadata['bias_codes']),
            tuple(round(32768*math.exp(-g/16)) for g in range(256)),device.alternating_horizontal)
    def kernel_params(self,node,config):
        return dict(vars(config))
    def work(self,node,config):
        return 16*3*64*2
    def describe_input_staging(self,node,config,tensor_name,port):
        return describe_partition_staging(config.io_views[tensor_name],port,'read','outer')
    def describe_output_staging(self,node,config,tensor_name,port):
        return describe_partition_staging(config.io_views[tensor_name],port,'write','outer')
    def output_staging_contract(self,node,config,tensor_name):
        return 'outer'
    def buffer_locations(self,node,config,anchor_row):
        locations=[]
        for lane in range(4):
            flow=row_flow(config.alternating_horizontal,anchor_row+lane,1)
            locations.extend((BufferLocation('in1',lane,flow.input_col,lane,PING_PONG_BANKS,reader=(0,lane)),
                BufferLocation('in2',lane,0,lane,(1,),reader=(0,lane)),
                BufferLocation('out1',lane,flow.output_col,lane,PING_PONG_BANKS)))
        return tuple(locations)
    def build_ports(self,node,config):
        return PortMap(inputs={node.inputs[0].name:PortBinding('in1',4,endpoints=kernel_endpoints(4,'in[0]')),
            node.inputs[1].name:PortBinding('in2',4,endpoints=kernel_endpoints(4,'in[1]'))},
            outputs={node.outputs[0].name:PortBinding('out1',4,endpoints=kernel_endpoints(4,'out[0]'))})
