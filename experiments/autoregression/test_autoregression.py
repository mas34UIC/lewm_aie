"""Milestone 1 only: VM reference/generation; explicit workstation simulation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from aie4ml.frontends.onnx import from_onnx
from aie4ml.simulation import read_aiesim_output
from .reference import graph, seeds, sequence, transform, ITERS, SHAPE
from .timing import completion_times

ROOT = Path(__file__).resolve().parent


def lower(path, feedback=True):
    model = from_onnx(graph(), {'Part': 'xilinx_vek280_base', 'AIEConfig': {
        'Iterations': ITERS, 'MaxTiles': 1, 'Optimize': 'throughput', 'SearchBuilds': 1},
        'LayerDirectives': {}}, output_dir=str(path), project_name='feedback_dense')
    if feedback:
        model.context.aie_config['Feedback'] = {'HistoryTokens': 3, 'SeedCodes': seeds()[:3].reshape(-1).tolist()}
    return model


def read_capture(path):
    values = [int(v) for _, frame, _ in read_aiesim_output(path) for v in frame]
    if len(values) != ITERS * 128:
        raise ValueError(f'Expected 1280 int8 codes (ten [4,32] frames); got {len(values)}')
    if any(not -128 <= v <= 127 for v in values):
        raise ValueError('Capture contains values outside signed int8 range')
    return np.asarray(values, dtype=np.int8).reshape(ITERS, *SHAPE)


def analyze(project, mode):
    data = project/f'{mode}simulator_output/data'
    actual_x = read_capture(data/'feedback_input.txt')
    actual_y = read_capture(data/'y_p0.txt')
    _, expected_y = sequence()
    checks = {'seed_inputs': np.array_equal(actual_x[:3], seeds()[:3]),
              'live_feedback': np.array_equal(actual_x[3:], actual_y[2:-1]),
              'dense_replay': np.array_equal(actual_y, transform(actual_x)),
              'trajectory': np.array_equal(actual_y, expected_y)}
    lines = [f'{k}: {v}' for k, v in checks.items()]
    lines += ['Multicast observers capture input and prediction; observation overhead included.',
              'Compiler resources include controller; AIE4ML logical resource estimate excludes it.']
    if mode == 'aie':
        pairs = np.column_stack((completion_times(data/'feedback_input.txt'),
                                 completion_times(data/'y_p0.txt')))
        lines += [f'invocation {i+1}: input_observed_ns={a}, prediction_observed_ns={b}, observation_gap_ns={b-a}'
                  for i, (a, b) in enumerate(pairs)]
        lines += [f'Feedback prediction spacing ns (seven steps): {np.diff(pairs[2:,1]).tolist()}',
                  'Observation gap is a boundary proxy, not kernel-only latency; inspect compiler resources in build tree.']
    return actual_x, actual_y, checks, lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ('write', 'x86', 'aie'):
        parser.add_argument('--' + flag, action='store_true')
    parser.add_argument('--aie-cycle-limit', type=int, default=100000,
                        help='Positive AIE simulation cycle limit (not a wall-clock timeout)')
    parser.add_argument('--analyze', type=Path, help='Analyze an existing build without compiling or simulating')
    parser.add_argument('--simulator', choices=('aie', 'x86'), default='aie', help='Capture type for --analyze')
    args = parser.parse_args()
    if args.aie_cycle_limit <= 0:
        parser.error('--aie-cycle-limit must be positive')
    if args.analyze is not None:
        if args.write or args.x86 or args.aie:
            parser.error('--analyze cannot be combined with --write, --x86 or --aie')
        actual_x, actual_y, checks, lines = analyze(args.analyze, args.simulator)
        lines.insert(0, f'Analysis only: {args.analyze.resolve()}; simulator={args.simulator}; no new simulation')
        archive = ROOT/'results'/f'{args.analyze.name}_analysis_{time.time_ns()}'
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        np.savez(archive.with_suffix('.npz'), inputs=actual_x, outputs=actual_y)
        print('\n'.join(lines))
        print(f'Saved {archive.with_suffix(".txt")}')
        if not all(checks.values()):
            raise AssertionError('Feedback validation failed; inspect captures')
        return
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
                    'aie_cycle_limit': args.aie_cycle_limit if mode == 'aie' else None,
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
                    variables={'AIESIM_FLAGS': f'--profile --simulation-cycle-timeout={args.aie_cycle_limit}'}
                    if mode == 'aie' else None)
        sim_seconds = time.perf_counter() - start
        capture = project/f'{mode}simulator_output/data/y_p0.txt'
        input_capture = project/f'{mode}simulator_output/data/feedback_input.txt'
        # Preserve even incomplete captures before the strict frame-count checks.
        archive.with_suffix('.input_capture.txt').write_text(input_capture.read_text())
        archive.with_suffix('.capture.txt').write_text(capture.read_text())
        actual_x, actual_y, checks, lines = analyze(project, mode)
        np.savez(archive.with_name(tag+'_actual.npz'), inputs=actual_x, outputs=actual_y)
        lines += [f'build wall seconds: {build_seconds:.3f}', f'simulation wall seconds: {sim_seconds:.3f}']
        archive.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
        print('\n'.join(lines))
        if not all(checks.values()):
            raise AssertionError('Feedback validation failed; inspect archived captures')


if __name__ == '__main__':
    main()
