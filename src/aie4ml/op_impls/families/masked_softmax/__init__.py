from ...family_registry import family_resolver
from ...registry import register_variant
from ..cached_attention.modules import ModuleResolver, ModuleVariant
@family_resolver('masked_softmax')
class Resolver(ModuleResolver):
    op_type='masked_softmax'
@register_variant
class Variant(ModuleVariant):
    op_type='masked_softmax'
    variant_id='masked_softmax.i8.groups2.v1'
    graph_header='masked_softmax_graph.h'
    graph_name='masked_softmax_graph'
    param_template='masked_softmax'
