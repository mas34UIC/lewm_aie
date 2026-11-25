"""Milestone 1 only: VM reference/generation; explicit workstation simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.report import _parse_timing
from aie4ml.simulation import build_io_layout, collect_outputs, read_aiesim_output
from .reference import graph, seeds, sequence, transform, ITERS, SHAPE

ROOT = Path(__file__).resolve().parent


def lower(path, feedback=True):
    model = from_onnx(graph(), {'Part': 'xilinx_vek280_base', 'AIEConfig': {
        'Iterations': ITERS, 'MaxTiles': 1, 'Optimize': 'throughput', 'SearchBuilds': 1},
        'LayerDirectives': {}}, output_dir=str(path), project_name='feedback_dense')
    if feedback:
        model.context.aie_config['Feedback'] = {'HistoryTokens': 3, 'SeedWords': pack(seeds()[:3]).tolist()}
    return model


def pack(x):
    return np.ascontiguousarray(x, dtype=np.int8).view('<i4').reshape(-1)


def read_capture(path):
    values = [int(v) for _, frame, _ in read_aiesim_output(path) for v in frame]
    if len(values) != ITERS * 32:
        raise ValueError(f'Expected 320 packed words; got {len(values)}')
    words = np.asarray([v & 0xffffffff for v in values], dtype='<u4')
    return words.view(np.int8).reshape(ITERS, *SHAPE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('write', 'x86', 'aie'):
        parser.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    expected_x, expected_y = sequence()
    print('Reference: ten invocations, three seeds, seven live feedback steps; exact int8 codes.')
    for mode in [m for m in ('x86', 'aie') if getattr(args, m)] or (['write'] if args.write else []):
        # Unique trees avoid stale compile/resource artifacts without destructive cleanup.
        tag = f'dense_{mode}_{time.time_ns()}'
        project = ROOT / 'build' / tag
        archive = ROOT / 'results' / tag
        archive.parent.mkdir(parents=True, exist_ok=True)
        model = lower(project)
        model.write()
        manifest = {'iterations': ITERS, 'history_tokens': 3, 'shape': SHAPE, 'scale': 2**-4,
                    'mode': mode, 'project': str(project), 'seed': 1901,
                    'onnx_sha256': hashlib.sha256(graph().SerializeToString()).hexdigest(),
                    'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                    'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
                    'resource_note': 'Compiler report includes controller; logical AIE4ML tile count excludes it.'}
        archive.with_suffix('.json').write_text(json.dumps(manifest, indent=2))
        np.savez(archive.with_suffix('.npz'), seeds=seeds(), inputs=expected_x, outputs=expected_y)
        print(f'Generated {project}')
        if mode == 'write':
            continue
        start = time.perf_counter()
        model.compile() if mode == 'x86' else model.build()
        build_seconds = time.perf_counter() - start
        start = time.perf_counter()
        # One simulator launch. Never call predict(), which assumes ordinary output frames.
        model.build('x86sim' if mode == 'x86' else 'aiesim',
                    variables={'AIESIM_FLAGS': '--profile'} if mode == 'aie' else None)
        sim_seconds = time.perf_counter() - start
        capture = project/f'{mode}simulator_output/data/y_p0.txt'
        input_capture = project/f'{mode}simulator_output/data/feedback_input.txt'
        actual_x = read_capture(input_capture)
        raw_y = next(iter(collect_outputs(project, mode, build_io_layout(model)).values()))
        output_values = [v for _, frame, _ in read_aiesim_output(capture) for v in frame]
        if len(output_values) != ITERS * 128 or np.any((raw_y < -128) | (raw_y > 127)):
            raise ValueError('Prediction capture must contain exactly ten signed int8 frames')
        actual_y = raw_y.astype(np.int8)
        if actual_y.shape != expected_y.shape:
            raise ValueError(f'Unexpected output shape {actual_y.shape}')
        archive.with_suffix('.input_capture.txt').write_text(input_capture.read_text())
        archive.with_suffix('.capture.txt').write_text(capture.read_text())
        np.savez(archive.with_name(tag+'_actual.npz'), inputs=actual_x, outputs=actual_y)
        checks = {'seed_inputs': np.array_equal(actual_x[:3], seeds()[:3]),
                  'live_feedback': np.array_equal(actual_x[3:], actual_y[2:-1]),
                  'dense_replay': np.array_equal(actual_y, transform(actual_x)),
                  'trajectory': np.array_equal(actual_y, expected_y)}
        lines = [f'{k}: {v}' for k, v in checks.items()]
        lines += [f'build wall seconds: {build_seconds:.3f}', f'simulation wall seconds: {sim_seconds:.3f}',
                  'Multicast observers capture input and prediction; observation overhead included.',
                  'Compiler resources include controller; AIE4ML logical resource estimate excludes it.']
        if mode == 'aie':
            input_times = _parse_timing(input_capture, 32)
            output_times = _parse_timing(capture, 128)
            if len(input_times) != ITERS or len(output_times) != ITERS:
                raise ValueError('Expected ten input and output completion timestamps')
            pairs = np.column_stack((input_times, output_times))
            lines += [f'invocation {i+1}: input_observed_ns={a}, prediction_observed_ns={b}, observation_gap_ns={b-a}'
                      for i, (a, b) in enumerate(pairs)]
            lines += [f'Feedback prediction spacing ns (seven steps): {np.diff(pairs[2:,1]).tolist()}',
                      'Observation gap is a boundary proxy, not kernel-only latency; inspect compiler resources in build tree.']
        archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines))
        if not all(checks.values()):
            raise AssertionError('Feedback validation failed; inspect archived captures')


if __name__ == '__main__':
    main()
