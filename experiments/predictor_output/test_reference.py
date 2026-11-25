import unittest
import numpy as np
from aie4ml.onnx_ops.predictor_output import fold_batchnorm,prepare_parameters,quantize_dense
from .reference import fixture,float_mlp,step,inputs,mlp_from_norm

class ReferenceTests(unittest.TestCase):
    def test_folding(self):
        f=fixture();x=inputs()[0].astype(float)/16
        for tiny in (False,True):
            if tiny: f['bn_var'][::7]=0;f['bn_gamma'][::11]=0
            w,b=fold_batchnorm(f)
            actual=np.maximum(x@w.T+b,0)@f['fc2_weight'].T+f['fc2_bias']
            np.testing.assert_allclose(actual,float_mlp(x,f),rtol=1e-11,atol=1e-11)

    def test_reference_replay_and_zero_gamma(self):
        f=fixture();f['ln_gamma'][:]=0;f['ln_beta'][:]=.125
        p=prepare_parameters(f);result=step(inputs()[1],p)
        np.testing.assert_array_equal(result['final_norm'],np.full((4,192),2,np.int8))
        replay=mlp_from_norm(result['final_norm'],p)
        np.testing.assert_array_equal(replay['prediction_output'],result['prediction_output'])

    def test_quantization_validation(self):
        p=quantize_dense(np.zeros((2,3)),np.zeros(2))
        self.assertEqual(p.weight_exp,0)
        for change in ('nan','var','shape','huge'):
            f=fixture()
            if change=='nan': f['ln_gamma'][0]=np.nan
            if change=='var': f['bn_var'][0]=-1
            if change=='shape': f['fc1_bias']=np.zeros(2)
            if change=='huge': f['fc1_weight'][:]=1e10
            with self.assertRaises(ValueError): prepare_parameters(f)

if __name__=='__main__': unittest.main()
