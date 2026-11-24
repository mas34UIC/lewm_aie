from ...family_registry import family_resolver
from ...registry import register_variant
from ..cached_attention.modules import ModuleResolver, ModuleVariant
@family_resolver('cached_qk')
class Resolver(ModuleResolver):
    op_type='cached_qk'
@register_variant
class Variant(ModuleVariant):
    op_type='cached_qk'
    variant_id='cached_qk.i8.groups2.v1'
    graph_header='cached_qk_graph.h'
    graph_name='cached_qk_graph'
    param_template='cached_qk'
