from ...family_registry import family_resolver
from ...registry import register_variant
from ..cached_attention.modules import ModuleResolver, ModuleVariant
@family_resolver('cached_value_product')
class Resolver(ModuleResolver):
    op_type='cached_value_product'
@register_variant
class Variant(ModuleVariant):
    op_type='cached_value_product'
    variant_id='cached_value_product.i8.groups2.v1'
    graph_header='cached_value_product_graph.h'
    graph_name='cached_value_product_graph'
    param_template='cached_value_product'
