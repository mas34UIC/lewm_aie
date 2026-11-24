from ....aie_types import QuantIntent, RoundingMode, SaturationMode
from ...family_registry import FamilyResolver, family_resolver

@family_resolver('cached_attention')
class CachedAttentionResolver(FamilyResolver):
    op_type = 'cached_attention'
    def validate_structure(self, node, device):
        expected = [((4,3072),8,4), ((4,2),32,0), ((4,1024),8,4)]
        if len(node.inputs)!=2 or len(node.outputs)!=1:
            raise ValueError('cached attention requires two inputs and one output')
        for tensor,(shape,width,frac) in zip((*node.inputs,*node.outputs),expected):
            if tuple(tensor.shape)!=shape or tensor.precision != QuantIntent(width,frac,True,RoundingMode.RND_CONV,SaturationMode.SAT):
                raise ValueError(f'{node.name}: unsupported shape or precision for {tensor.name}')
