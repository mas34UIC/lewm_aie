"""VM-only protocol/import/generation/analysis checks. No Vitis invocation."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.onnx_ops.cached_attention import make_cached_attention_model
from .protocol import command, replay, MAX_VERSION
from .test_attention import stimulus, analyze

class StageBTests(unittest.TestCase):
    def test_commands_and_rejection(self):
        self.assertEqual(command('restore',MAX_VERSION),2**31-1)
        for version in (0,True,-1,MAX_VERSION+1):
            with self.assertRaises(ValueError):command('save',version)
        for workload in ('regression','replacement','performance'):
            bias,feeds,expected,labels=stimulus(workload)
            self.assertEqual(expected.shape,(10,4,1024))
            self.assertEqual(len(labels),10)
            for word in (2,4,command('restore',2)):
                bad=feeds['control'].copy();bad[2,:,1]=word
                with self.assertRaises(ValueError):replay(bias,feeds['qkv_q'],bad)
            bad=feeds['qkv_q'].copy();bad[1,1,1024]^=1
            with self.assertRaises(ValueError):replay(bias,bad,feeds['control'])

    def test_opt_in_generation(self):
        bias,feeds,_,_=stimulus()
        for enabled in (False,True):
            with tempfile.TemporaryDirectory() as tmp:
                model=from_onnx(make_cached_attention_model(bias,shared_prefix=enabled),
                    {'Part':'xilinx_vek280_base','AIEConfig':{'Iterations':10,'MaxTiles':16,'Optimize':'resource'},'LayerDirectives':{}},output_dir=tmp)
                model.write()
                self.assertEqual([n.op_type for n in model.context.ir.logical.nodes],['cached_qk','masked_softmax','cached_value_product'])
                params=(Path(tmp)/'src/parameters.h').read_text()
                self.assertEqual(params.count(f'SHARED_PREFIX = {str(enabled).lower()}'),2)
                self.assertEqual(params.count('STATE_BYTES = SHARED_PREFIX ? 6144 : 4096'),2)
                for name in ('cached_qk','cached_value_product'):
                    graph=(Path(tmp)/f'src/kernels/{name}/{name}_graph.h').read_text()
                    self.assertIn('std::vector<int8_t>(ConfigT::STATE_BYTES,0)',graph)
                # Descriptor remains four int32 values; softmax needs only valid length.
                self.assertIn('out2_t = int32',params)

    def test_saved_capture_analysis(self):
        _,_,expected,labels=stimulus()
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'aiesimulator_output/data';data.mkdir(parents=True)
            ports=[]
            for lane in range(4):
                ports.append(dict(port=lane,elements=1024,mapping=list(range(lane*1024,(lane+1)*1024))))
                (data/f'y_p{lane}.txt').write_text(''.join(f'T {i*100} ns\n'+ ' '.join(map(str,row))+'\n' for i,row in enumerate(expected[:,lane])))
            (root/'prefix_manifest.json').write_text(json.dumps(dict(outputs=ports,labels=labels,workload='regression')))
            np.save(root/'expected.npy',expected)
            self.assertIn('mismatches=0/40960',analyze(root,'aie')[0])
            (data/'y_p0.txt').write_text('T 0 ns\n0\n')
            with self.assertRaises(ValueError):analyze(root,'aie')

if __name__=='__main__':unittest.main()
