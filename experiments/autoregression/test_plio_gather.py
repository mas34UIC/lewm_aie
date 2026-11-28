"""Generation and replay checks for output-side-only compiler isolation."""
import hashlib
import tempfile
import unittest
from pathlib import Path
import numpy as np
from jinja2 import Environment, FileSystemLoader
from aie4ml.feedback import feedback_context
from .test_adapters import lower
from .test_full_block import write_external_inputs, analyze, reuse_predictor_placement
from .block_reference import fixture, sequence, save_fixture
from experiments.cached_block.reference import stimulus


class PlioGatherTests(unittest.TestCase):
    def test_wiring_and_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=lower(root,6)
            m.context.aie_config['Feedback']['Mode']='plio-gather'
            m.write()
            f=feedback_context(m.context)
            self.assertEqual(f['external_ports'],[0])
            write_external_inputs(m,{'x_q':np.zeros((10,4,192),dtype=np.int8)})
            self.assertTrue((root/'data/ifm_c0.txt').exists())
            app=(root/'app.cpp').read_text()
            for token in ('controller','diagnostic_source','scatter[','observed_input','feedback_input.txt'):
                self.assertNotIn(token,app.replace("    // Compiler places this extra controller around the predictor's pinned tiles.\n",''))
            self.assertIn('connect<>(gather.out[0], diagnostic_sink.in[0])',app)
            self.assertIn('connect<>(dut.ofm[ch], plio_ofm[ch].in[0])',app)
            self.assertIn('plio_ofm[6]',app)
            source=(root/'src/kernels/rollout_diagnostic/rollout_diagnostic.cpp').read_text()
            self.assertNotIn('rollout_source',source)
            self.assertNotIn('frames[',source)
            self.assertNotIn('rollout_scatter',(root/'src/kernels/rollout_adapters/rollout_adapters.cpp').read_text())
            # Full-block physical index pattern, preserving all twelve inputs.
            f['external_ports']=list(range(12))
            env=Environment(loader=FileSystemLoader('src/aie4ml/templates/firmware'))
            app=env.get_template('app.cpp.jinja').render(feedback=f,layers=[],
                graph_plan={'graph_input_count':12,'graph_output_count':6},plio_bitwidth=128,iterations=10)
            self.assertEqual(app.count('input_plio::create'),12)
            for i in range(12):
                self.assertIn(f'connect<>(plio_data[{i}].out[0], dut.ifm[{i}])',app)

    def test_selective_consumers(self):
        import copy
        from aie4ml.feedback import write_feedback_sources
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);m=lower(root,6);m.write()
            ports=m.context.ir.physical.plan['io_ports']
            first=next(p for p in ports if p['direction']=='input')
            first['endpoint']='norm1_aie.in1[0]'
            second=copy.deepcopy(first);second.update(port=8,endpoint='dynamic_affine_add_residual_msa_aie.in3[0]')
            ports.append(second)
            config=m.context.aie_config['Feedback']
            config.update(Mode='plio-gather',FrameCodes=list(range(-128,128))*30)
            env=Environment(loader=FileSystemLoader('src/aie4ml/templates/firmware'))
            for selection,chosen in [('norm',[0]),('residual',[8]),('both',[0,8])]:
                for observer in (False,True):
                    config.update(SourceInputs=selection,ObserveSource=observer)
                    f=feedback_context(m.context)
                    self.assertEqual([p['port'] for p in f['scatter_inputs']],chosen)
                    self.assertEqual(set(f['external_ports']),{0,8}-set(chosen))
                    app=env.get_template('app.cpp.jinja').render(feedback=f,layers=[],graph_plan={'graph_input_count':9,'graph_output_count':6},plio_bitwidth=128,iterations=10)
                    self.assertEqual('observed_input;' in app,observer)
                    for port in (0,8):
                        self.assertEqual(f'plio_data[{port}].out[0], dut.ifm[{port}]' in app,port not in chosen)
                    self.assertEqual(app.count('connect<>(diagnostic_source.out[0], scatter['),len(chosen))
                    write_feedback_sources(root,f)
                    cpp=(root/'src/kernels/rollout_diagnostic/rollout_diagnostic.cpp').read_text()
                    self.assertIn('frames[7680]',cpp)
                    self.assertIn(','.join(map(str,config['FrameCodes'])),cpp)
            second['endpoint']='unexpected.in[0]'
            with self.assertRaises(ValueError):feedback_context(m.context)

    def test_placement_reuse_rejects_arithmetic_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/'new',Path(tmp)/'baseline'
            for root in (a,b):
                (root/'src/weights').mkdir(parents=True)
                (root/'src/graph_plan.h').write_text('same graph')
                (root/'src/top_graph.h').write_text('same type')
                (root/'src/weights/w.h').write_text('same weights')
                (root/'aie_pipeline.json').write_text('{}')
            original='int col_placement=1; int width=192;'
            (a/'src/parameters.h').write_text(original)
            (b/'src/parameters.h').write_text('int col_placement=7; int width=192;')
            reuse_predictor_placement(a,b)
            self.assertEqual((a/'src/parameters.h').read_text(),(b/'src/parameters.h').read_text())
            (b/'src/parameters.h').write_text('int col_placement=7; int width=64;')
            with self.assertRaises(ValueError):reuse_predictor_placement(a,b)

    def test_replay_without_input_capture(self):
        p,r,_,_=fixture();b,f=stimulus('performance')
        x,tr=sequence(p,r,b,f,actual_inputs=f['x_q'])
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_fixture(root/'rollout_fixture.npz',p,r,b,f)
            inputs=root/'data';inputs.mkdir()
            (inputs/'ifm_c0.txt').write_text(' '.join(map(str,x.reshape(-1))))
            hashes={'ifm_c0.txt':hashlib.sha256((inputs/'ifm_c0.txt').read_bytes()).hexdigest()}
            output=root/'aiesimulator_output/data';output.mkdir(parents=True)
            (output/'y_p0.txt').write_text(''.join(f'T {i*1000} ns\n'+' '.join(map(str,row))+'\n'
                for i,row in enumerate(tr['prediction_output'].reshape(10,768))))
            manifest={'topology':'plio-gather','external_input_sha256':hashes,
                'feedback':{'outputs':[dict(port=0,elements=768,mapping=list(range(768)))]}}
            arrays,checks,lines=analyze(root,'aie',manifest)
            self.assertTrue(all(checks.values()))
            self.assertNotIn('live_feedback',checks);self.assertNotIn('seed_inputs',checks)
            self.assertTrue(any('No input observer' in line for line in lines))
            self.assertFalse(any('Dependent prediction' in line for line in lines))
            np.testing.assert_array_equal(arrays['outputs'],tr['prediction_output'])
            manifest.update(observe_source=True,evaluate_fifo_depth=True)
            capture=output/'feedback_input.txt'
            capture.write_text(' '.join(map(str,x.reshape(-1))))
            _,checks,lines=analyze(root,'aie',manifest)
            self.assertTrue(checks['source_frames_exact'])
            self.assertTrue(any('not a hardware performance' in line for line in lines))
            bad=x.copy();bad[4,0,0]+=1
            capture.write_text(' '.join(map(str,bad.reshape(-1))))
            self.assertFalse(analyze(root,'aie',manifest)[1]['source_frames_exact'])
            (inputs/'ifm_c0.txt').write_text('changed')
            with self.assertRaises(ValueError):analyze(root,'aie',manifest)


if __name__=='__main__':unittest.main()
