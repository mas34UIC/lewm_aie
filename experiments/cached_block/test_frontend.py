import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnxruntime as ort
from aie4ml.onnx_ops.conditional_block import build_cached_block_model, BOUNDARIES
from .reference import parameters, stimulus, sequence
from .test_cached_block import lower, clean_build, ROOT

class FrontendTests(unittest.TestCase):
    def test_all_prefix_imports(self):
        p=parameters();bias,feeds=stimulus()
        for entry in ('projection','block'):
            for boundary in (BOUNDARIES[2:6] if entry=='projection' else BOUNDARIES):
                with self.subTest(entry=entry,boundary=boundary),tempfile.TemporaryDirectory() as d:
                    graph=build_cached_block_model(p,bias,entry=entry,boundary=boundary)
                    model=lower(graph,Path(d))
                    model.context.aie_config['SearchBuilds']=1
                    model.write()
                    ops=[n.op_type for n in model.context.ir.logical.nodes]
                    if BOUNDARIES.index(boundary)>=4:
                        for op in ('cached_qk','masked_softmax','cached_value_product'): self.assertIn(op,ops)
                    self.assertEqual(list(graph.graph.output[0].type.tensor_type.shape.dim)[0].dim_value,4)

    def test_standard_onnx_prefix(self):
        p=parameters();bias,feeds=stimulus()
        for entry,boundary in [('projection','qkv'),('block','mod_msa')]:
            graph=build_cached_block_model(p,bias,entry=entry,boundary=boundary)
            session=ort.InferenceSession(graph.SerializeToString(),providers=['CPUExecutionProvider'])
            expected=sequence(feeds,p,bias,entry)[boundary]
            inputs={v.name:feeds[v.name][0] for v in graph.graph.input}
            actual=np.rint(session.run(None,inputs)[0]*16).astype(np.int8)
            np.testing.assert_array_equal(actual,expected[0])

    def test_cleanup_guard(self):
        for path in (ROOT,ROOT/'build',ROOT/'results',ROOT/'build/../../layer'):
            with self.assertRaises(ValueError): clean_build(path)

if __name__=='__main__': unittest.main()
