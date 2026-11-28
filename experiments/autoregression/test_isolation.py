"""Graph-generation checks for compiler isolation; no Vitis."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from .test_adapters import lower, sequence
from .test_full_block import main, analyze
from .block_reference import fixture, sequence as block_sequence, save_fixture
from aie4ml.feedback import feedback_context


class IsolationTests(unittest.TestCase):
    def test_topologies(self):
        for mode in ('closed-loop','acyclic'):
            for output in ('stream','buffer'):
                with self.subTest(mode=mode,output=output),tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp);m=lower(root,6)
                    c=m.context.aie_config['Feedback'];c.update(Mode=mode,ScatterOutput=output)
                    c['FrameCodes']=sequence()[0].reshape(-1).tolist()
                    m.write()
                    app=(root/'app.cpp').read_text()
                    cpp=(root/'src/kernels/rollout_adapters/rollout_adapters.cpp').read_text()
                    if mode=='acyclic':
                        self.assertNotIn('controller.',app)
                        self.assertIn('connect<>(diagnostic_source.out[0], scatter[0].in[0])',app)
                        self.assertIn('connect<>(gather.out[0], diagnostic_sink.in[0])',app)
                        self.assertNotIn('diagnostic_sink.out',app)
                        self.assertNotIn('diagnostic_source.in',app)
                        header=(root/'src/kernels/rollout_diagnostic/rollout_diagnostic.h').read_text()
                        self.assertIn('void run(output_stream<int8>* forward)',header)
                        self.assertIn('void run(input_stream<int8>* prediction)',header)
                        source=(root/'src/kernels/rollout_diagnostic/rollout_diagnostic.cpp').read_text()
                        codes=[int(v) for v in source.split('= {',1)[1].split('};',1)[0].split(',')]
                        np.testing.assert_array_equal(codes,sequence()[0].reshape(-1))
                        c['FrameCodes']=c['FrameCodes'][:-1]
                        with self.assertRaises(ValueError):feedback_context(m.context)
                    else:
                        self.assertIn('connect<>(gather.out[0], controller.in[0])',app)
                        self.assertNotIn('diagnostic_source',app)
                        self.assertIn('chess_separator_scheduler(1)',(root/'src/kernels/rollout_controller/rollout_controller.cpp').read_text())
                    if output=='buffer':
                        self.assertIn('dimensions(scatter[0].out[0]) = { 768 }',app)
                        self.assertIn('output_buffer<int8>& shard',cpp)
                        self.assertIn('aie::store_v(shard.data()',cpp)
                    else:self.assertIn('output_stream<int8>* shard',cpp)

    def test_acyclic_analysis(self):
        p,r,b,f=fixture();x,tr=block_sequence(p,r,b,f)
        # Deliberately break live-feedback relationship while preserving prerecorded history.
        x[3:]=7
        _,tr=block_sequence(p,r,b,f,actual_inputs=x)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_fixture(root/'rollout_fixture.npz',p,r,b,f)
            np.save(root/'diagnostic_inputs.npy',x)
            data=root/'x86simulator_output/data';data.mkdir(parents=True)
            (data/'feedback_input.txt').write_text(' '.join(map(str,x.reshape(-1))))
            (data/'y_p0.txt').write_text(' '.join(map(str,tr['prediction_output'].reshape(-1))))
            manifest={'topology':'acyclic','feedback':{'outputs':[dict(port=0,elements=768,mapping=list(range(768)))]}}
            _,checks,lines=analyze(root,'x86',manifest)
            self.assertNotIn('live_feedback',checks)
            self.assertTrue(all(checks.values()))
            self.assertIn('ACYCLIC DIAGNOSTIC ONLY',lines[0])

    def test_compile_only_skips_simulator(self):
        # Exercise control flow with real model generation on the small dense boundary.
        from . import test_full_block as harness
        with tempfile.TemporaryDirectory() as tmp:
            calls=[]
            def small_lower(path,*args):
                m=lower(path,6)
                m.build=lambda *args,**kwargs:calls.append((args,kwargs))
                return m,'testhash'
            argv=['test_full_block','--aie','--compile-only','--search-builds','1']
            with patch.object(harness,'ROOT',Path(tmp)),patch.object(harness,'lower',small_lower),patch.object(harness,'write_external_inputs'),patch.object(sys,'argv',argv):
                main()
            self.assertEqual(calls,[((),{})])
            summary=next((Path(tmp)/'results').glob('*.txt')).read_text()
            self.assertIn('no simulation',summary)
            calls.clear()
            with patch.object(harness,'ROOT',Path(tmp)),patch.object(harness,'lower',small_lower),patch.object(harness,'write_external_inputs'),patch.object(sys,'argv',argv+['--evaluate-fifo-depth']):
                main()
            self.assertEqual(calls,[((),{'variables':{'EVALUATE_FIFO_DEPTH':'true'}})])
            makefile=Path('src/aie4ml/templates/firmware/Makefile.jinja').read_text()
            standalone=makefile.split('ifeq ($(EVALUATE_FIFO_DEPTH), true)')[1].split('endif')[0]
            self.assertIn('--aie.evaluate-fifo-depth',standalone)
            self.assertNotIn('disablePathBalancing',standalone)


if __name__=='__main__':unittest.main()
