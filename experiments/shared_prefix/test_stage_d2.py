"""D2 reference and scheduling tests; no Vitis required."""
import unittest
import tempfile
from pathlib import Path
from experiments.autoregression.block_reference import save_fixture
import numpy as np
from aie4ml.feedback import seed_schedule
from experiments.autoregression.test_adapters import sequence as dense_sequence
from .rollout_reference import fixture, sequence, compare, SCHEDULE
from .test_rollout import compare_baselines, analyze

class StageD2Tests(unittest.TestCase):
    def test_schedule_validation(self):
        self.assertEqual(seed_schedule(),[0,1,2]+[-1]*7)
        for invalid in ([],[-1]*10,[0]*9,[3]*10,[True]*10):
            with self.assertRaises(ValueError):seed_schedule(invalid)
        x,y=dense_sequence(SCHEDULE)
        np.testing.assert_array_equal(x[6],x[2])
        for i in (3,4,5,7,8,9):np.testing.assert_array_equal(x[i],y[i-1])

    def test_independent_rollouts_and_replay(self):
        p,r,b,f=fixture();x,rows=sequence(p,r,b,f)
        ex,expanded=sequence(p,r,b,f,expanded=True)
        np.testing.assert_array_equal(x,ex)
        for key in rows:np.testing.assert_array_equal(rows[key],expanded[key])
        shared=dict(inputs=x,outputs=rows['prediction_output']);baselines=[]
        for case in ('group0','group1'):
            bx,by=sequence(*fixture(case),case)
            baselines.append(dict(inputs=bx,outputs=by['prediction_output']))
        compare_baselines(shared,*baselines)
        checks,*_=compare(x,shared['outputs'],p,r,b,f,'shared')
        self.assertTrue(all(checks.values()))
        corrupted=x.copy();corrupted[6]=shared['outputs'][5]
        if np.array_equal(corrupted[6],x[6]):corrupted[6,0,0]^=1
        checks,*_=compare(corrupted,shared['outputs'],p,r,b,f,'shared')
        self.assertFalse(checks['seed_inputs'])

    def test_capture_analysis_and_truncation(self):
        p,r,b,f=fixture();x,rows=sequence(p,r,b,f)
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data=root/'x86simulator_output/data';data.mkdir(parents=True)
            save_fixture(root/'rollout_fixture.npz',p,r,b,f)
            for name,array in [('feedback_input',x),('y_p0',rows['prediction_output'])]:
                (data/(name+'.txt')).write_text('\n'.join(' '.join(map(str,row)) for row in array.reshape(10,768))+'\n')
            manifest={'case':'shared','external_hashes':{},'feedback':{'outputs':[{'port':0,'elements':768,'mapping':list(range(768))}]}}
            arrays,checks,_=analyze(root,'x86',manifest)
            self.assertTrue(all(checks.values()))
            np.testing.assert_array_equal(arrays['outputs'],rows['prediction_output'])
            capture=data/'y_p0.txt';capture.write_text(' '.join(capture.read_text().split()[:-1]))
            with self.assertRaises(ValueError):analyze(root,'x86',manifest)

if __name__=='__main__':unittest.main()
