import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
from .block_reference import fixture, sequence, save_fixture, load_fixture, compare, ACTION_SCHEDULE
from .test_full_block import analyze


class FullBlockTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p,cls.r,cls.b,cls.f=fixture()
        cls.x,cls.traces=sequence(cls.p,cls.r,cls.b,cls.f)

    def test_physical_manifest_serialization(self):
        from aie4ml.ir.graph import PhysicalIR
        from aie4ml.op_impls.utils.tensor_view import TraversalStep
        physical=PhysicalIR()
        step=TraversalStep(dimension=0,stride=16,wrap=12)
        physical.plan={'io_ports':[{'staging':{'tile_traversal':[step]}}]}
        manifest={'io_ports':physical.to_dict()['plan']['io_ports']}
        restored=json.loads(json.dumps(manifest))
        self.assertEqual(restored['io_ports'][0]['staging']['tile_traversal'],
                         [{'dimension':0,'stride':16,'wrap':12}])
        self.assertIs(physical.plan['io_ports'][0]['staging']['tile_traversal'][0],step)

    def test_sequence_and_replay(self):
        x,y=self.x,self.traces['prediction_output']
        np.testing.assert_array_equal(x[3:],y[2:-1])
        np.testing.assert_array_equal(x[:3],self.f['x_q'][:3])
        self.assertEqual(ACTION_SCHEDULE[2:],[f'candidate_action_{i}' for i in range(8)])
        self.assertEqual(int(self.f['control'][...,1].sum()),4)
        self.assertFalse(np.any(self.f['control'][...,0]))
        checks,d,drift,_,_=compare(x,y,self.p,self.r,self.b,self.f)
        self.assertTrue(all(checks.values())); self.assertEqual(int(d.max()),0);self.assertEqual(int(drift.max()),0)
        poisoned={k:v.copy() for k,v in self.f.items()};poisoned['x_q'][3:]=-99
        np.testing.assert_array_equal(sequence(self.p,self.r,self.b,poisoned)[1]['prediction_output'],y)
        self.assertTrue(any(not np.array_equal(a,b) for a,b in zip(y[2:-1],y[3:])))
        corrupted=y.copy();corrupted[8,0,0]=np.int8(int(y[8,0,0])+4)
        checks,*_=compare(x,corrupted,self.p,self.r,self.b,self.f)
        self.assertFalse(checks['stateful_replay_within_one_code']);self.assertFalse(checks['live_feedback'])

    def test_history_and_conditioning_matter(self):
        reset={k:v.copy() for k,v in self.f.items()};reset['control'][...,1]=1
        _,tr=sequence(self.p,self.r,self.b,reset,actual_inputs=self.x)
        self.assertFalse(np.array_equal(tr['prediction_output'],self.traces['prediction_output']))
        shifted={k:v.copy() for k,v in self.f.items()}
        for k in shifted:
            if k not in ('x_q','control'):shifted[k]=np.roll(shifted[k],1,axis=0)
        _,tr=sequence(self.p,self.r,self.b,shifted,actual_inputs=self.x)
        self.assertFalse(np.array_equal(tr['prediction_output'],self.traces['prediction_output']))

    def test_saved_fixture_reanalysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);save_fixture(root/'rollout_fixture.npz',self.p,self.r,self.b,self.f)
            p,r,b,f=load_fixture(root/'rollout_fixture.npz')
            np.testing.assert_array_equal(sequence(p,r,b,f)[1]['prediction_output'],self.traces['prediction_output'])
            data=root/'aiesimulator_output/data';data.mkdir(parents=True)
            def save(name,values,offset):
                (data/name).write_text(''.join(f'T {i*1000+offset} ns\n'+' '.join(map(str,row))+'\n' for i,row in enumerate(values)))
            save('feedback_input.txt',self.x.reshape(10,768),0)
            # Deliberately different physical output layout, plus trailing padding.
            outputs=[]
            for i in range(2):
                mapping=list(range(i*384,(i+1)*384))+[-1]*16
                values=np.pad(self.traces['prediction_output'].reshape(10,768)[:,i*384:(i+1)*384],((0,0),(0,16)))
                save(f'y_p{i}.txt',values,100+i*10)
                outputs.append(dict(port=i,mapping=mapping,elements=400))
            _,checks,lines=analyze(root,'aie',{'feedback':{'outputs':outputs}})
            self.assertTrue(all(checks.values()))
            self.assertIn('Observed history initialization to first future prediction ns: 2110.0',lines)
            (data/'y_p1.txt').write_text('T 0 ns\n0')
            with self.assertRaises(ValueError):analyze(root,'aie',{'feedback':{'outputs':outputs}})


if __name__=='__main__':unittest.main()
