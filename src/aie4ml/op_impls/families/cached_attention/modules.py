"""Fixed four-lane contracts shared by the three independently placed stages."""
from dataclasses import dataclass
import math
from ....aie_types import QuantIntent, RoundingMode, SaturationMode
from ....errors import ConfigRefused
from ...base import OpImplVariant, BufferLocation, PING_PONG_BANKS, row_flow
from ...common_types import PortBinding, PortMap, kernel_endpoints
from ...utils import ParallelismConfig, build_tensor_view, describe_partition_staging
from ...utils.precision import resolve_exact_storage_dtype
from ...family_registry import FamilyResolver

def intent(width,frac,signed=True):
    return QuantIntent(width,frac,signed,RoundingMode.RND_CONV,SaturationMode.SAT)
Q=(3072,8,4,True); C=(2,32,0,True); D=(4,32,0,True); S=(48,8,4,True); P=(48,8,8,False); Y=(1024,8,4,True)
CONTRACTS={'cached_qk':([Q,C],[S,D]),'masked_softmax':([S,D],[P]),'cached_value_product':([Q,P,D],[Y])}
class ModuleResolver(FamilyResolver):
    def validate_structure(self,node,device):
        ins,outs=CONTRACTS[self.op_type]
        if len(node.inputs)!=len(ins) or len(node.outputs)!=len(outs): raise ValueError('invalid port count')
        for t,(cols,w,f,s) in zip((*node.inputs,*node.outputs),ins+outs):
            if tuple(t.shape)!=(4,cols) or t.precision!=intent(w,f,s): raise ValueError(f'{node.name}: invalid shape/precision for {t.name}')
@dataclass(frozen=True)
class ModuleConfig:
    precision: dict
    parallelism: object
    io_views: dict
    bias_codes: tuple
    exp_lut: tuple
    alternating_horizontal: bool
    shared_prefix: bool
class ModuleVariant(OpImplVariant):
    plevel=10
    supported_directives=frozenset({'parallelism'})
    def matches(self,node,device,directives): return device.generation=='AIE-ML'
    def resolve(self,node,device,directives,input_contracts):
        p=directives.get('parallelism') or {}
        if p.get('cas_num',4)!=4 or p.get('cas_length',1)!=1 or p.get('contract','outer')!='outer': raise ConfigRefused('requires four outer lanes')
        views={}; precision={}
        for direction,ts in [('inputs',node.inputs),('outputs',node.outputs)]:
            for i,t in enumerate(ts):
                views[t.name]=build_tensor_view(node,t,direction,full_inner=t.shape[1],tile_inner=t.shape[1],tile_inner_raw=t.shape[1],full_outer=4,tile_outer=1,tile_outer_raw=1)
                precision[('in' if direction=='inputs' else 'out')+str(i+1)]=resolve_exact_storage_dtype(t.precision,namespace=t.name,layer_name=node.name)
        return ModuleConfig(precision,ParallelismConfig(cas_num=4,contract='outer'),views,tuple(node.metadata.get('bias_codes',[0]*48)),tuple(round(32768*math.exp(-g/16)) for g in range(256)),device.alternating_horizontal,bool(node.metadata.get("shared_prefix",False)))
    def input_precision(self,config,role):
        roles={'cached_qk':['qkv','control'],'masked_softmax':['scores','descriptor'],'cached_value_product':['qkv','probabilities','descriptor']}[self.op_type]
        return config.precision['in'+str(roles.index(role)+1)]
    def output_precision(self,config): return config.precision['out1']
    def kernel_params(self,node,config): return vars(config)
    def work(self,node,config): return 3072 if self.op_type!='masked_softmax' else 48
    def describe_input_staging(self,node,config,tensor_name,port): return describe_partition_staging(config.io_views[tensor_name],port,'read','outer')
    def describe_output_staging(self,node,config,tensor_name,port): return describe_partition_staging(config.io_views[tensor_name],port,'write','outer')
    def output_staging_contract(self,node,config,tensor_name): return 'outer'
    def buffer_locations(self,node,config,anchor_row):
        loc=[]
        for c in range(4):
            flow=row_flow(config.alternating_horizontal,anchor_row+c,1)
            for i,t in enumerate(node.inputs):
                # Small controls share the local bank; primary data uses neighboring buffers.
                small=t.precision.width==32
                loc.append(BufferLocation('in'+str(i+1),c,0 if small else flow.input_col,c,(1,) if small else PING_PONG_BANKS,reader=(0,c)))
            for i,t in enumerate(node.outputs): loc.append(BufferLocation('out'+str(i+1),c,flow.output_col,c,PING_PONG_BANKS))
        return tuple(loc)
    def build_ports(self,node,config):
        return PortMap(inputs={t.name:PortBinding('in'+str(i+1),4,endpoints=kernel_endpoints(4,f'in[{i}]')) for i,t in enumerate(node.inputs)},outputs={t.name:PortBinding('out'+str(i+1),4,endpoints=kernel_endpoints(4,f'out[{i}]')) for i,t in enumerate(node.outputs)})
