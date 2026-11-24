"""VM-safe cached-attention importer and control-contract regressions."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from onnx import TensorProto, numpy_helper
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.cached_attention import make_cached_attention_model
from .test_cached_attention import stimulus, validate_controls


class CachedFrontendTests(unittest.TestCase):
    def lower(self, graph, directory):
        return from_onnx(graph, {'Part':'xilinx_vek280_base',
                         'AIEConfig':{'Iterations':10,'MaxTiles':8},'LayerDirectives':{}},
                         output_dir=directory,project_name='cached_test')

    def test_registration_precision_and_generated_state(self):
        bias, feeds, expected = stimulus()
        validate_controls(feeds['control'])
        self.assertEqual(expected.shape,(10,4,1024))
        with tempfile.TemporaryDirectory() as directory:
            model=self.lower(make_cached_attention_model(bias, modular=False),directory)
            node=model.context.ir.logical.nodes[0]
            self.assertEqual(node.op_type,'cached_attention')
            self.assertTrue(node.metadata['stateful'])
            self.assertEqual(node.inputs[1].precision.frac,0)
            self.assertEqual(node.inputs[1].precision.width,32)
            model.write()
            model.write_inputs(feeds,quantize_in=False)
            graph=(Path(directory)/'src/kernels/cached_attention/cached_attention_graph.h').read_text()
            self.assertIn('kk[c].param[0]',graph)
            self.assertIn('bank(tileCol, tileRow, 2)',graph)
            self.assertIn('single_buffer(kk[c].in[1])',graph)
            # Constructor ABI regression: Vitis generated dummyRef<void>()
            # for the dependent array-reference/raw graph-array handoff.
            self.assertIn('std::vector<int8_t>(ConfigT::CACHE_BYTES, 0)',graph)
            self.assertNotIn('state[c]',graph)
            header=(Path(directory)/'src/kernels/cached_attention/cached_attention.h').read_text()
            self.assertIn('cached_attention_kernel(int8_t (&storage)[8192])',header)
            self.assertIn('int8_t (&state)[8192]',header)
            self.assertIn('REGISTER_PARAMETER(state)',header)
            params=(Path(directory)/'src/parameters.h').read_text()
            self.assertIn('CACHE_BYTES = 8192',params)

    def test_rejects_control_dtype_and_qkv_scale(self):
        bias,_,_=stimulus()
        for change in ('control','scale'):
            graph=make_cached_attention_model(bias, modular=False)
            if change=='control':
                graph.graph.input[1].type.tensor_type.elem_type=TensorProto.INT8
            else:
                graph.graph.initializer[0].CopyFrom(numpy_helper.from_array(np.float32(2**-5),'qkv_scale'))
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    model=self.lower(graph,directory)
                    model.write()

    def test_bias_validation(self):
        for bias in (np.zeros((16,3),np.float32),np.zeros((3,16),np.int32),
                     np.full((16,3),2**31-1,np.int32)):
            with self.assertRaises(ValueError): make_cached_attention_model(bias, modular=False)

    def test_control_validation(self):
        _,feeds,_=stimulus()
        valid=feeds['control']
        for bad in (valid.astype(np.int8),valid[:,:3],np.zeros_like(valid)):
            with self.assertRaises(ValueError): validate_controls(bad)
        for value in ([-1,1],[2,1],[0,2]):
            bad=valid.copy(); bad[0]=value
            with self.assertRaises(ValueError): validate_controls(bad)
        bad=valid.copy(); bad[0,1]=[1,1]
        with self.assertRaises(ValueError): validate_controls(bad)


if __name__=='__main__': unittest.main()
