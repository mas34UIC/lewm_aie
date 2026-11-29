"""Reference and ONNX checks for the complete predictor prefix boundary."""
import unittest
import numpy as np
from onnx import helper
from aie4ml.onnx_ops.predictor_output import make_predictor_output_model, prepare_parameters
from experiments.predictor_output.reference import fixture as head_fixture
from .block_reference import fixture, references, PAIR_MAP


class StageD1Tests(unittest.TestCase):
    def test_complete_predictor_reference_equivalence(self):
        head=prepare_parameters(head_fixture())
        for workload in ('equivalence','replacement','performance'):
            params,bias,cases=fixture(workload)
            rows=references(params,bias,cases,output_params=head)
            for row in rows.values():
                self.assertEqual(row['final_norm'].shape,(10,4,192))
                self.assertEqual(row['prediction_hidden'].shape,(10,4,2048))
                self.assertEqual(row['prediction_output'].shape,(10,4,192))
                self.assertEqual(row['prediction_output'].dtype,np.int8)
            if workload=='equivalence':
                for key in ('final_norm','prediction_hidden','prediction_output'):
                    np.testing.assert_array_equal(rows['shared'][key],rows['independent'][key][PAIR_MAP])

    def test_builder_prefix_flag_and_head_contract(self):
        head=prepare_parameters(head_fixture());params,bias,_=fixture('equivalence')
        default=make_predictor_output_model(head,block_params=params,bias_q=bias)
        disabled=make_predictor_output_model(head,block_params=params,bias_q=bias,shared_prefix=False)
        self.assertEqual(default.SerializeToString(),disabled.SerializeToString())
        for enabled in (False,True):
            model=make_predictor_output_model(head,block_params=params,bias_q=bias,shared_prefix=enabled)
            cache=[n for n in model.graph.node if n.op_type in ('LeWMCachedQK','LeWMCachedValueProduct')]
            self.assertEqual(len(cache),2)
            for n in cache:
                attrs={a.name:helper.get_attribute_value(a) for a in n.attribute}
                self.assertEqual(attrs['shared_prefix'],int(enabled))
            norms=[n for n in model.graph.node if n.op_type=='LayerNormalization']
            self.assertEqual(len(norms),3)
            final=next(n for n in norms if n.name=='predictor_output_norm')
            self.assertEqual(next(helper.get_attribute_value(a) for a in final.attribute if a.name=='epsilon'),2**-8)
            self.assertNotIn('BatchNormalization',[n.op_type for n in model.graph.node])
            self.assertEqual([d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim],[4,192])
        with self.assertRaises(ValueError):make_predictor_output_model(head,shared_prefix=True)

if __name__=='__main__':unittest.main()
