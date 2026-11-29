"""Modular interfaces, workload timing, and shared C++ arithmetic checks."""
import shutil
import re
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.cached_attention import make_cached_attention_model
from .test_cached_attention import stimulus, validate_controls, ITERS
from .timing import summarize

class ModuleTests(unittest.TestCase):
    def test_workloads_and_generation(self):
        for workload in ('performance','regression'):
            bias,feeds,expected=stimulus(workload)
            self.assertEqual(expected.shape,(ITERS,4,1024))
            validate_controls(feeds['control'])
            with tempfile.TemporaryDirectory() as directory:
                model=from_onnx(make_cached_attention_model(bias),{'Part':'xilinx_vek280_base',
                    'AIEConfig':{'Iterations':ITERS,'MaxTiles':16},'LayerDirectives':{}},output_dir=directory)
                self.assertEqual([n.op_type for n in model.context.ir.logical.nodes],['cached_qk','masked_softmax','cached_value_product'])
                descriptor=model.context.ir.logical.nodes[0].outputs[1]
                self.assertEqual(descriptor.precision.width,32)
                self.assertEqual(len(descriptor.consumers),2)
                model.write();model.write_inputs(feeds,quantize_in=False)
                params=(Path(directory)/'src/parameters.h').read_text()
                self.assertIn('out2_t = int32',params)
                # app.cpp compiles these configurations with the host compiler.
                for index, name in enumerate(('cached_qk', 'masked_softmax', 'cached_value_product'), 1):
                    with self.subTest(workload=workload, module=name):
                        config = re.search(rf'struct L{index}Cfg\s*\{{(.*?)(?=\n\}};)', params, re.S)
                        self.assertIsNotNone(config)
                        self.assertRegex(config.group(1), r'CAS_NUM\s*=\s*4\s*;')
                        self.assertRegex(config.group(1), r'CAS_LENGTH\s*=\s*1\s*;')
                        sources = Path(directory) / 'src/kernels' / name
                        header = (sources / f'{name}.h').read_text()
                        for symbol in ('aie::set_rounding', 'aie::set_saturation',
                                       'aie::rounding_mode', 'aie::saturation_mode'):
                            self.assertNotIn(symbol, header)
                        if name != 'masked_softmax':
                            self.assertIn('int8_t (&state)[ConfigT::STATE_BYTES]', header)
                            self.assertIn('REGISTER_PARAMETER(state)', header)
                            self.assertIn('SHARED_PREFIX = false', config.group(1))
                            self.assertIn('STATE_BYTES = SHARED_PREFIX ? 6144 : 4096', config.group(1))
                            self.assertIn(f'{name}_kernel(int8_t (&storage)[ConfigT::STATE_BYTES])', header)
                        if name == 'cached_value_product':
                            self.assertIn('cached_value_product_kernel(int8_t (&storage)[ConfigT::STATE_BYTES]);', header)
                            cpp = (sources / f'{name}.cpp').read_text()
                            self.assertRegex(cpp, r'cached_value_product_kernel<ConfigT>::cached_value_product_kernel\(int8_t \(&storage\)\[ConfigT::STATE_BYTES\]\)\s*:\s*state\(storage\)')
                            self.assertIn('aie::set_rounding(aie::rounding_mode::conv_even)', cpp)
                            self.assertIn('aie::set_saturation(aie::saturation_mode::saturate)', cpp)

    def test_timing_uses_layout(self):
        from unittest.mock import patch
        from .timing import report_workload
        import contextlib
        import io
        _,feeds,_=stimulus()
        layout={'physical':{'plan':{'io_ports':[
            {'direction':'output','port':2,'staging':{'io_tiling_dimension':[4,192]}},
            {'direction':'output','port':7,'staging':{'io_tiling_dimension':[4,96]}}]}}}
        with patch('experiments.kv_cache.timing._pipeline',return_value=layout), patch('experiments.kv_cache.timing._parse_timing',return_value=list(range(10))) as parse, contextlib.redirect_stdout(io.StringIO()):
            report_workload(Path('/unused'),feeds['control'],'performance')
        self.assertEqual([call.args[1] for call in parse.call_args_list],[768,384])

    def test_report_scopes(self):
        from aie4ml.report import format_report
        text=format_report({'project':'test','aie_clock_ghz':1.25,
            'latency':{'latency_cc':100},
            'critical_path':{'cycles':200,'chain':['qk']}})
        self.assertIn('not first-sample decomposition',text)
        self.assertIn('requires matching per-invocation measurements',text)
        self.assertNotIn('output streams out',text)

    def test_timing(self):
        _,feeds,_=stimulus()
        rows,intervals=summarize(np.arange(10)*100,feeds['control'])
        self.assertEqual([r['valid'] for r in rows],[1,2]+[3]*8)
        self.assertEqual(intervals,[100]*7)
        _,feeds,_=stimulus('regression')
        rows,_=summarize(np.arange(10)*100,feeds['control'])
        self.assertEqual([r['valid'] for r in rows],[1,1,2,2,3,3,3,1,3,2])
        with self.assertRaises(ValueError): summarize([1],feeds['control'])

    @unittest.skipUnless(shutil.which('g++'),'host C++ compiler unavailable')
    def test_actual_shared_softmax_cpp(self):
        # Execute the actual header on the host, with exhaustive sorted score gaps.
        header=Path('src/aie4ml/templates/nnet_utils/attention_common/softmax.h').resolve()
        lut=','.join(str(round(32768*np.exp(-g/16))) for g in range(256))
        source='''#include <cassert>
#include "HEADER"
int main() {
 const uint16_t lut[256]={LUT};
 for(int valid=1;valid<=3;++valid) for(int a=0;a<256;++a) for(int b=0;b<256;++b) {
   int8_t s[3]={127,int8_t(127-a),int8_t(127-b)}; uint8_t out[3];
   lewm_softmax_row(s,out,valid,lut);
   unsigned weights[3]={lut[0],lut[a],lut[b]},den=0;
   for(int k=0;k<valid;++k) den+=weights[k];
   for(int k=0;k<valid;++k) {
     unsigned n=weights[k]*256u,q=n/den,r=n%den;
     if(2*r>den || (2*r==den && (q&1))) ++q;
     assert(out[k]==(q>255?255:q));
   }
 }
}'''.replace('HEADER',str(header)).replace('LUT',lut)
        with tempfile.TemporaryDirectory() as d:
            cpp=Path(d)/'test.cpp';cpp.write_text(source)
            exe=Path(d)/'test'
            subprocess.run(['g++','-std=c++17','-O2',str(cpp),'-o',str(exe)],check=True)
            subprocess.run([str(exe)],check=True)

if __name__=='__main__': unittest.main()
