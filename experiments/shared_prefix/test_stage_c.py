import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from .block_reference import fixture,references,PAIR_MAP
from .test_block import analyze_case,compare_pair,lower

class StageCTests(unittest.TestCase):
    def test_reference_equivalence(self):
        for workload in ('equivalence','replacement','performance'):
            p,b,c=fixture(workload);r=references(p,b,c)
            self.assertEqual(r['shared']['layer_output'].shape,(10,4,192))
        p,b,c=fixture('equivalence');r=references(p,b,c)
        compare_pair(r['shared']['layer_output'],r['independent']['layer_output'])
        bad=r['shared']['layer_output'].copy();bad[8,0,0]^=1
        with self.assertRaises(AssertionError):compare_pair(bad,r['independent']['layer_output'])

    def test_common_history_and_default_control_validation(self):
        from experiments.cached_block.reference import sequence
        p,b,c=fixture('equivalence')
        for name,values in c['shared'].items():
            if name!='control':
                np.testing.assert_array_equal(values[:2],np.repeat(values[:2,:1],4,axis=1))
        with self.assertRaises(ValueError):sequence(c['shared'],p,b)
        bad={k:v.copy() for k,v in c['shared'].items()}
        bad['control'][2,:,1]=11  # restore missing version2
        with self.assertRaises(ValueError):sequence(bad,p,b,shared_prefix=True)

    def test_capture_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'x86simulator_output/data';data.mkdir(parents=True)
            expected=np.zeros((10,4,192),dtype=np.int8);np.save(root/'expected.npy',expected)
            m=dict(case='shared',workload='equivalence',input_hashes={},outputs=[dict(port=0,elements=768,mapping=list(range(768)))])
            (root/'block_manifest.json').write_text(json.dumps(m))
            capture=data/'y_p0.txt';capture.write_text(' '.join(['1']*7680))
            self.assertEqual(analyze_case(root,'x86')[0].shape,expected.shape)
            capture.write_text(' '.join(['2']*7680))
            with self.assertRaises(AssertionError):analyze_case(root,'x86')
            capture.write_text('1')
            with self.assertRaises(ValueError):analyze_case(root,'x86')

if __name__=='__main__':unittest.main()
