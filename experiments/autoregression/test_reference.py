import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnxruntime as ort
from aie4ml.feedback import feedback_context
from .reference import graph, sequence, seeds, transform
from .test_autoregression import lower, pack, read_capture


class FeedbackTests(unittest.TestCase):
    def test_onnx_trajectory(self):
        xs, ys = sequence()
        session = ort.InferenceSession(graph().SerializeToString(), providers=['CPUExecutionProvider'])
        for x, y in zip(xs, ys):
            actual = np.rint(session.run(None, {'x_q': x})[0]*16).astype(np.int8)
            np.testing.assert_array_equal(actual, y)
        np.testing.assert_array_equal(xs[3:], ys[2:-1])
        self.assertFalse(np.any(np.abs(ys.astype(int)) >= 127))
        for a, b in zip(ys[2:-1], ys[3:]):
            self.assertFalse(np.array_equal(a, b))
        poisoned = seeds(); poisoned[3:] = -99
        np.testing.assert_array_equal(sequence(poisoned)[1], ys)

    def test_packed_capture(self):
        x, _ = sequence()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'capture.txt'
            path.write_text('T 0 ns\n'+'\n'.join(map(str, pack(x)))+'\n')
            np.testing.assert_array_equal(read_capture(path), x)
            path.write_text('0\n')
            with self.assertRaises(ValueError): read_capture(path)

    def test_generation_and_opt_out(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            model = lower(path)
            model.write()
            app = (path/'app.cpp').read_text()
            self.assertIn('connect<>(controller.out[0], dut.ifm[0])', app)
            self.assertIn('connect<>(dut.ofm[ch], controller.in[0])', app)
            self.assertNotIn('input_plio::create', app)
            self.assertNotIn('event::start_profiling', app)
            self.assertIn('rollout_seeds[96]', (path/'src/kernels/rollout_controller/rollout_seeds.h').read_text())
            with self.assertRaises(ValueError): model.predict(seeds())
            model.context.aie_config['Feedback']['SeedWords'] = []
            with self.assertRaises(ValueError): feedback_context(model.context)
            del model.context.aie_config['Feedback']
            model.write()
            ordinary = (path/'app.cpp').read_text()
            self.assertIn('input_plio::create', ordinary)
            self.assertNotIn('controller =', ordinary)


if __name__ == '__main__': unittest.main()
