import tempfile
import unittest
from pathlib import Path
import numpy as np
import onnxruntime as ort
from aie4ml.feedback import feedback_context
from .reference import graph, sequence, seeds
from .test_autoregression import lower, read_capture, analyze
from .timing import completion_times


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

    def test_int8_capture_and_timing(self):
        x, _ = sequence()
        x[0, 0, :2] = [-128, 127]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'capture.txt'
            path.write_text(''.join(f'T {i*100} ns\n'+' '.join(map(str, frame.reshape(-1)))+'\nTLAST\n'
                                    for i, frame in enumerate(x)))
            np.testing.assert_array_equal(read_capture(path), x)
            np.testing.assert_array_equal(completion_times(path), np.arange(10)*100)
            for count in (0, 1279, 1281):
                with self.subTest(count=count):
                    path.write_text('0\n'*count)
                    with self.assertRaises(ValueError): read_capture(path)
            for value in (-129, 128, 2**40):
                with self.subTest(value=value):
                    path.write_text(str(value)+'\n'+'0\n'*1279)
                    with self.assertRaises(ValueError): read_capture(path)

    def test_stream_timing_without_tlast_and_reanalysis(self):
        xs, ys = sequence()
        with tempfile.TemporaryDirectory() as d:
            project = Path(d)
            data = project/'aiesimulator_output/data'
            data.mkdir(parents=True)
            for filename, values, offset in [('feedback_input.txt', xs, 0), ('y_p0.txt', ys, 100)]:
                beats = values.reshape(-1, 16)
                text = ''.join(f'T {(i*10+offset)*1000} ps\n'+' '.join(map(str, beat))+'\n'
                               for i, beat in enumerate(beats))
                (data/filename).write_text(text)
            ax, ay, checks, lines = analyze(project, 'aie')
            np.testing.assert_array_equal(ax, xs)
            np.testing.assert_array_equal(ay, ys)
            self.assertTrue(all(checks.values()))
            p = data/'feedback_input.txt'
            expected = np.arange(7, 80, 8)*10
            np.testing.assert_array_equal(completion_times(p), expected)
            # DMA-style TLASTs may also occur within a logical frame.
            p.write_text(p.read_text().replace('\nT', '\nTLAST\nT')+'TLAST\n')
            np.testing.assert_array_equal(completion_times(p), expected)

    def test_timing_rejects_incomplete_and_untimed_data(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'capture.txt'
            for text in ('T 0 ns\n'+'1 '*112,
                         'T 0 ns\n'+'1 '*1281,
                         '1 '*1280,
                         'T 2 ns\n'+'1 '*640+'\nT 1 ns\n'+'1 '*640):
                p.write_text(text)
                with self.assertRaises(ValueError): completion_times(p)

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
            kernel_dir = path/'src/kernels/rollout_controller'
            seed_header = (kernel_dir/'rollout_seeds.h').read_text()
            self.assertIn('alignas(32) static const int8 rollout_seeds[384]', seed_header)
            emitted_seeds = [int(v) for v in seed_header.split('{')[1].split('}')[0].split(',')]
            np.testing.assert_array_equal(emitted_seeds, seeds()[:3].reshape(-1))
            header = (kernel_dir/'rollout_controller.h').read_text()
            self.assertIn('input_stream<int8>* feedback, output_stream<int8>* forward', header)
            self.assertIn('alignas(32) int8 previous[ROLLOUT_ELEMENTS]', header)
            source = (kernel_dir/'rollout_controller.cpp').read_text()
            self.assertIn('#include <aie_api/aie.hpp>', source)
            self.assertIn('#include <aie_api/aie_adf.hpp>', source)
            self.assertNotIn('#include <aie_adf.hpp>', source)
            self.assertIn('readincr_v<16>(feedback)', source)
            self.assertIn('#if defined(__AIENGINE__)', source)
            separator = source.index('chess_separator_scheduler(1);')
            self.assertLess(source.index('writeincr(forward, value);'), separator)
            self.assertLess(separator, source.index('readincr_v<16>(feedback)'))
            self.assertNotIn('input_stream<int32>', header + source)
            with self.assertRaises(ValueError): model.predict(seeds())
            config = model.context.aie_config['Feedback']
            valid = config['SeedCodes']
            for invalid in (None, [], valid[:-1], valid+[0], tuple(valid),
                            [-129]+valid[1:], [128]+valid[1:], [1.0]+valid[1:], [True]+valid[1:]):
                config['SeedCodes'] = invalid
                with self.assertRaises(ValueError): feedback_context(model.context)
            config['SeedCodes'] = [-128, 127]+valid[2:]
            feedback_context(model.context)
            del config['SeedCodes']
            config['SeedWords'] = [0]*96
            with self.assertRaises(ValueError): feedback_context(model.context)
            del model.context.aie_config['Feedback']
            model.write()
            ordinary = (path/'app.cpp').read_text()
            self.assertIn('input_plio::create', ordinary)
            self.assertNotIn('controller =', ordinary)


if __name__ == '__main__': unittest.main()
