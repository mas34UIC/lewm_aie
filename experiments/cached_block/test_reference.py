import unittest
import numpy as np
from .reference import parameters, stimulus, sequence, affine, dense, BlockReference

class ReferenceTests(unittest.TestCase):
    def test_workloads_and_zero_gate(self):
        p=parameters()
        for workload in ('performance','regression'):
            bias,feeds=stimulus(workload)
            out=sequence(feeds,p,bias)
            np.testing.assert_array_equal(out['qkv'],out['qkv_repacked'])
            np.testing.assert_array_equal(out['layer_output'][4,0],feeds['x_q'][4,0])
            self.assertEqual(out['layer_output'].shape,(10,4,192))
            # Independent engines per group match the interleaved block.
            engines={g:BlockReference(p,bias) for g in (0,1)}
            for i,ctl in enumerate(feeds['control']):
                row={k:v[i] for k,v in feeds.items()}
                actual=engines[int(ctl[0,0])].step(row)
                np.testing.assert_array_equal(actual['layer_output'],out['layer_output'][i])

    def test_integer_dense_and_affine(self):
        from aie4ml.onnx_ops.conditional_block import DenseParams
        x=np.array([[-3,-1,1,3]],dtype=np.int8)
        p=DenseParams(np.eye(4,dtype=np.int8),-1,None)
        np.testing.assert_array_equal(dense(x,p),[[-2,0,0,2]])
        np.testing.assert_array_equal(affine(x,np.zeros_like(x),x,-6,-4),x)
        hi=np.full((1,4),127,dtype=np.int8)
        np.testing.assert_array_equal(affine(hi,hi,hi,-5,-5),hi)
        saturated=DenseParams(np.full((2,4),127,dtype=np.int8),-7,None)
        np.testing.assert_array_equal(dense(hi,saturated),[[127,127]])

    def test_replay_projection_from_block_qkv_input(self):
        p=parameters();bias,feeds=stimulus()
        out=sequence(feeds,p,bias)
        replay=dict(feeds,x_q=out['mod_msa'])
        projection=sequence(replay,p,bias,'projection')
        for key in projection: np.testing.assert_array_equal(projection[key],out[key])

if __name__=='__main__': unittest.main()
