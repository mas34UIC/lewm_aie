"""Reference and generation checks; never invokes Vitis."""
import copy
import json
from jinja2 import Environment, FileSystemLoader
from pathlib import Path
import tempfile
import unittest
import numpy as np
from aie4ml.feedback import feedback_context
from .test_adapters import lower, sequence, analyze, graph
import onnxruntime as ort


class AdapterTests(unittest.TestCase):
    def test_onnx(self):
        x,y=sequence()
        session=ort.InferenceSession(graph().SerializeToString(),providers=["CPUExecutionProvider"])
        for a,b in zip(x,y):
            np.testing.assert_array_equal(np.rint(session.run(None,{"x_q":a})[0]*16).astype(np.int8),b)
        self.assertFalse(np.any(np.abs(y.astype(int))>=127))

    def test_layouts_generation_and_captures(self):
        signatures=[]
        for budget in (6,12):
            with self.subTest(budget=budget), tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); model=lower(root,budget); model.write()
                f=feedback_context(model.context)
                signatures.append([(p['port'],p['mapping']) for p in f['inputs']])
                self.assertFalse(f['direct'])
                self.assertEqual(len(f['outputs']),6)
                app=(root/'app.cpp').read_text()
                self.assertIn('gather.out[0], controller.in[0]',app)
                self.assertNotIn('input_plio::create',app)
                self.assertIn('ROLLOUT_ELEMENTS 768',(root/'src/kernels/rollout_controller/rollout_config.h').read_text())
                x,y=sequence()
                # Emulate adapter indexing, including input copies and output reconstruction.
                for p in f['inputs']:
                    m=np.array(p['mapping']); good=m>=0
                    shard=np.zeros((10,len(m)),dtype=np.int8)
                    shard[:,good]=x.reshape(10,768)[:,m[good]]
                    np.testing.assert_array_equal(shard[:,good],x.reshape(10,768)[:,m[good]])
                data=root/'aiesimulator_output/data';data.mkdir(parents=True)
                def save(name,values):
                    (data/name).write_text(''.join(f'T {i*1000} ns\n'+' '.join(map(str,row))+'\n' for i,row in enumerate(values)))
                save('feedback_input.txt',x.reshape(10,768))
                for p in f['outputs']:
                    m=np.array(p['mapping']); good=m>=0
                    vals=np.zeros((10,len(m)),dtype=np.int8); vals[:,good]=y.reshape(10,768)[:,m[good]]
                    save(f'y_p{p["port"]}.txt',vals)
                ax,ay,checks,_=analyze(root,'aie',{'feedback':f})
                self.assertTrue(all(checks.values())); np.testing.assert_array_equal(ay,y)
                (data/'feedback_input.txt').write_text('T 0 ns\n'+'0 '*767)
                with self.assertRaises(ValueError): analyze(root,'aie',{'feedback':f})
                # Extra non-feedback tensors remain ordinary PLIOs.
                plan=model.context.ir.physical.plan
                original=copy.deepcopy(plan['io_ports'])
                extra=copy.deepcopy(next(p for p in original if p['direction']=='input'))
                extra.update(tensor='conditioning',port=99)
                plan['io_ports'].append(extra)
                self.assertEqual(feedback_context(model.context)['external_ports'],[99])
                env=Environment(loader=FileSystemLoader('src/aie4ml/templates/firmware'))
                app=env.get_template('app.cpp.jinja').render(feedback=feedback_context(model.context),
                    graph_plan={'graph_input_count':100,'graph_output_count':6},layers=[],plio_bitwidth=128,iterations=10)
                self.assertIn('plio_data[99].out[0], dut.ifm[99]',app)
                plan['io_ports']=copy.deepcopy(original)
                # Replicated input consumers are legal; ambiguous output coverage is not.
                duplicate=copy.deepcopy(next(p for p in original if p['direction']=='input'))
                duplicate['port']=98;plan['io_ports'].append(duplicate)
                feedback_context(model.context)
                duplicate=copy.deepcopy(next(p for p in original if p['direction']=='output'))
                duplicate['port']=99;plan['io_ports'].append(duplicate)
                with self.assertRaises(ValueError): feedback_context(model.context)
                plan['io_ports']=copy.deepcopy(original)
                # Physical transfer padding is preserved and excluded from reconstruction.
                for p in plan['io_ports']:
                    if p['direction']=='output':
                        p['staging']['transfer_bytes']=f['outputs'][0]['elements']+16
                padded=feedback_context(model.context)
                self.assertEqual(padded['outputs'][0]['mapping'][-16:],[-1]*16)
                plan['io_ports']=copy.deepcopy(original)
                plan['io_ports']=[p for p in plan['io_ports'] if not(p['direction']=='output' and p['port']==f['outputs'][0]['port'])]
                with self.assertRaises(ValueError): feedback_context(model.context)
        self.assertNotEqual(signatures[0],signatures[1])


if __name__=='__main__': unittest.main()
