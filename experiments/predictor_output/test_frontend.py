import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnxruntime as ort
from aie4ml.onnx_ops.predictor_output import prepare_parameters,make_predictor_output_model,BOUNDARIES
from aie4ml.onnx_ops.conditional_block import build_cached_block_model,build_cached_block_parts
from experiments.cached_block.reference import parameters,stimulus
from .reference import fixture,inputs,sequence
from .test_predictor_output import lower

class FrontendTests(unittest.TestCase):
    def test_ort_all_head_boundaries(self):
        p=prepare_parameters(fixture());x=inputs();ref=sequence(x,p)
        for b in BOUNDARIES:
            g=make_predictor_output_model(p,boundary=b)
            session=ort.InferenceSession(g.SerializeToString(),providers=['CPUExecutionProvider'])
            for i in (0,1):
                actual=np.clip(np.rint(session.run(None,{'x_q':x[i]})[0]*16),-128,127).astype(np.int8)
                np.testing.assert_array_equal(actual,ref[b][i])

    def test_integer_mlp_from_identical_codes(self):
        import onnx
        from onnx import helper, TensorProto
        from aie4ml.onnx_ops.conditional_block import GraphParts,add_dq,add_dense
        from .reference import mlp_from_norm
        p=prepare_parameters(fixture());parts=GraphParts([],[],[])
        x=add_dq(parts,'x_q',-4,'input')
        h=add_dense(parts,x,p.fc1,'fc1',-4,x_exp=-4,relu=True)
        y=add_dense(parts,h,p.fc2,'fc2',-4,x_exp=-4)
        graph=helper.make_graph(parts.nodes,'mlp',[helper.make_tensor_value_info('x_q',TensorProto.INT8,[4,192])],
            [helper.make_tensor_value_info(h,TensorProto.FLOAT,[4,2048]),helper.make_tensor_value_info(y,TensorProto.FLOAT,[4,192])],initializer=parts.initializers)
        model=helper.make_model(graph,opset_imports=[helper.make_operatorsetid('',17)],ir_version=9)
        session=ort.InferenceSession(model.SerializeToString(),providers=['CPUExecutionProvider'])
        for x in inputs():
            expected=mlp_from_norm(x,p)
            for actual,name in zip(session.run(None,{'x_q':x}),('prediction_hidden','prediction_output')):
                np.testing.assert_array_equal(np.rint(actual*16).astype(np.int8),expected[name])

    def test_head_generation(self):
        p=prepare_parameters(fixture())
        for b in BOUNDARIES:
            with self.subTest(boundary=b),tempfile.TemporaryDirectory() as d:
                model=lower(make_predictor_output_model(p,boundary=b),Path(d))
                model.context.aie_config['SearchBuilds']=1
                model.write();model.write_inputs({'x_q':inputs()},quantize_in=False)
                ops=[n.op_type for n in model.context.ir.logical.nodes]
                self.assertIn('layer_norm',ops)
                self.assertNotIn('batch_norm',ops)

    def test_composition_preserves_block(self):
        bp=parameters();bias,_=stimulus();p=prepare_parameters(fixture())
        old=build_cached_block_model(bp,bias)
        new=make_predictor_output_model(p,block_params=bp,bias_q=bias)
        self.assertEqual([n.SerializeToString() for n in old.graph.node],
                         [n.SerializeToString() for n in new.graph.node[:len(old.graph.node)]])
        self.assertEqual([v.SerializeToString() for v in old.graph.input],[v.SerializeToString() for v in new.graph.input])
        with tempfile.TemporaryDirectory() as d:
            model=lower(new,Path(d),240)
            self.assertEqual(sum(n.op_type=='layer_norm' for n in model.context.ir.logical.nodes),3)

if __name__=='__main__': unittest.main()
