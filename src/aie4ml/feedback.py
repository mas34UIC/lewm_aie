"""Opt-in feedback wiring derived from the resolved physical IO layout."""
import numpy as np
from .simulation import IOPortLayout, _extract_port_tile
from .aie_types import AIEDataType


def port_mapping(port):
    """Physical transfer offsets -> logical flattened indices; -1 denotes padding."""
    shape = port.numpy_boundary_shape
    indices = np.arange(np.prod(shape), dtype=np.int32).reshape((1, *shape)) + 1
    tile = _extract_port_tile(indices, port).reshape(-1) - 1
    count = port.transfer_bytes // (port.dtype.width // 8)
    return np.pad(tile, (0, count-len(tile)), constant_values=-1).tolist()


DEFAULT_SEED_SCHEDULE = [0, 1, 2] + [-1] * 7


def seed_schedule(value=None):
    """Ten calls: seed index 0..2, or -1 for the previous prediction."""
    value = DEFAULT_SEED_SCHEDULE if value is None else value
    if (not isinstance(value, list) or len(value) != 10
            or any(type(v) is not int or v not in (-1, 0, 1, 2) for v in value)
            or value[0] == -1):
        raise ValueError('SeedSchedule requires ten seed indices 0..2 or -1, starting with a seed')
    return list(value)


def feedback_context(ctx):
    config = ctx.aie_config.get('Feedback')
    if config is None:
        return None
    if config.get('HistoryTokens') != 3 or int(ctx.aie_config['Iterations']) != 10:
        raise ValueError('Feedback requires HistoryTokens=3 and Iterations=10')
    ports = ctx.ir.physical.plan['io_ports']
    names = {}
    for direction, key in [('input', 'InputTensor'), ('output', 'OutputTensor')]:
        available = {p['tensor'] for p in ports if p['direction'] == direction}
        name = config.get(key)
        if name is None and len(available) == 1:
            name = next(iter(available))
        if name not in available:
            raise ValueError(f'Feedback requires an unambiguous {key}')
        names[direction] = name
    selected = {}
    shape = None
    for direction in ('input', 'output'):
        selected[direction] = []
        for p in sorted(ports, key=lambda x: x['port']):
            if p['direction'] != direction or p['tensor'] != names[direction]:
                continue
            layout = IOPortLayout(p['port'], p['tensor'], p['staging'], AIEDataType.from_dict(p['dtype']))
            if shape is None:
                shape = layout.numpy_boundary_shape
            if (shape not in ((4, 32), (4, 192)) or layout.numpy_boundary_shape != shape
                    or layout.dtype.width != 8 or not layout.dtype.signed or layout.dtype.frac != 4):
                raise ValueError('Feedback requires matching [4,32] or [4,192] int8 / 2^-4 boundaries')
            mapping = port_mapping(layout)
            if len(mapping) % 16:
                raise ValueError('Feedback transfers must contain whole 16-byte vectors')
            selected[direction].append({'port': p['port'], 'mapping': mapping, 'elements': len(mapping)})
        coverage = np.zeros(np.prod(shape), dtype=int)
        for p in selected[direction]:
            for index in p['mapping']:
                if index >= 0:
                    coverage[index] += 1
        if np.any(coverage == 0) or (direction == 'output' and np.any(coverage != 1)):
            raise ValueError('Feedback requires complete coverage and nonoverlapping output shards')
    elements = int(np.prod(shape))
    seeds = config.get('SeedCodes')
    if (not isinstance(seeds, list) or len(seeds) != 3*elements
            or any(type(v) is not int or not -128 <= v <= 127 for v in seeds)):
        raise ValueError(f'Feedback requires {3*elements} signed int8 SeedCodes')
    mode = config.get('Mode', 'closed-loop')
    scatter_output = config.get('ScatterOutput', 'stream')
    if mode not in ('closed-loop', 'acyclic', 'plio-gather') or scatter_output not in ('stream', 'buffer'):
        raise ValueError('Invalid feedback Mode or ScatterOutput')
    source_inputs = config.get('SourceInputs', 'none')
    if source_inputs not in ('none', 'norm', 'residual', 'both'):
        raise ValueError('Invalid SourceInputs')
    if mode != 'plio-gather' and (source_inputs != 'none' or config.get('ObserveSource', False)):
        raise ValueError('Selective inputs require plio-gather mode')
    if config.get('ObserveSource', False) and source_inputs == 'none':
        raise ValueError('ObserveSource requires a source')
    scatter_inputs = selected['input'] if mode != 'plio-gather' else []
    if source_inputs != 'none':
        roles = {'norm': 'norm1_aie', 'residual': 'dynamic_affine_add_residual_msa_aie'}
        role_ports = {}
        for role, consumer in roles.items():
            matches = [p['port'] for p in ports if p['direction']=='input'
                       and p['tensor']==names['input'] and p['endpoint'].split('.')[0]==consumer]
            if not matches:
                raise ValueError(f'Missing expected latent consumer {consumer}')
            role_ports[role] = matches
        if set(sum(role_ports.values(), [])) != {p['port'] for p in selected['input']}:
            raise ValueError('Unexpected latent consumer in selective-input diagnostic')
        chosen = sum(role_ports.values(), []) if source_inputs == 'both' else role_ports[source_inputs]
        scatter_inputs = [p for p in selected['input'] if p['port'] in chosen]
    has_source = mode == 'acyclic' or source_inputs != 'none'
    observe_input = mode != 'plio-gather' or config.get('ObserveSource', False)
    frames = config.get('FrameCodes')
    if has_source and (not isinstance(frames, list) or len(frames) != 10*elements
            or any(type(v) is not int or not -128 <= v <= 127 for v in frames)):
        raise ValueError('Acyclic diagnostic requires ten complete signed int8 FrameCodes')
    direct = all(len(selected[d]) == 1 and selected[d][0]['mapping'] == list(range(elements))
                 for d in selected) and not config.get('ForceAdapters', False) and mode == 'closed-loop' and scatter_output == 'stream'
    return dict(mode=mode, scatter_output=scatter_output, frames=frames if has_source else None,
                has_source=has_source, observe_input=observe_input, scatter_inputs=scatter_inputs,
                emitter='diagnostic_source' if has_source else 'controller',
                receiver='diagnostic_sink' if mode != 'closed-loop' else 'controller', history_tokens=3, elements=elements, shape=list(shape), seeds=seeds, seed_schedule=seed_schedule(config.get('SeedSchedule')),
                inputs=selected['input'], outputs=selected['output'], direct=direct,
                external_ports=[p['port'] for p in ports if p['direction']=='input' and p['port'] not in {q['port'] for q in scatter_inputs}],
                input_tensor=names['input'], output_tensor=names['output'])


def copy_segments(mapping):
    """Coalesce physical positions into contiguous logical runs or padding."""
    result = []
    for physical, logical in enumerate(mapping):
        if result:
            start, origin, count = result[-1]
            if (origin < 0 and logical < 0) or (origin >= 0 and logical == origin+count):
                result[-1] = (start, origin, count+1)
                continue
        result.append((physical, logical, 1))
    return result


def scatter_body(mapping, buffered=False):
    lines = []
    i = 0
    while i < len(mapping):
        chunk = mapping[i:i+16]
        start = chunk[0]
        vector = start >= 0 and start % 16 == 0 and chunk == list(range(start,start+16))
        if vector:
            end = i+16
            while end < len(mapping) and mapping[end:end+16] == list(range(start+end-i,start+end-i+16)):
                end += 16
            operation = (f'aie::store_v(shard.data()+{i}+j, ' if buffered else 'writeincr(shard, ')
            lines.append(f' for (int j=0;j<{end-i};j+=16) '+operation+f'aie::load_v<16>(frame.data()+{start}+j));')
            i = end
        elif all(v < 0 for v in chunk):
            lines.append(f' aie::store_v(shard.data()+{i}, aie::zeros<int8,16>());' if buffered else ' writeincr(shard, aie::zeros<int8,16>());')
            i += 16
        else:
            # Small unaligned or mixed-padding fragment; no runtime index table.
            lines.append(' { alignas(32) int8 fragment[16];')
            lines.extend(f' fragment[{j}] = '+('0;' if v<0 else f'frame.data()[{v}];') for j,v in enumerate(chunk))
            lines.append(f' aie::store_v(shard.data()+{i},aie::load_v<16>(fragment)); }}' if buffered else ' writeincr(shard,aie::load_v<16>(fragment)); }')
            i += 16
    return '\n'.join(lines)+'\n'


def gather_body(mapping, shard):
    lines = []
    for physical, logical, count in copy_segments(mapping):
        if logical < 0:
            continue
        # Both addresses must align; otherwise retain the exact scalar copy.
        lead = min(count, (-physical)%16) if physical%16 == logical%16 else count
        bulk = (count-lead)//16*16
        if lead:
            lines.append(f' for(int j=0;j<{lead};++j) values[{logical}+j]={shard}.data()[{physical}+j];')
        if bulk:
            lines.append(f' for(int j=0;j<{bulk};j+=16) aie::store_v(values+{logical+lead}+j, aie::load_v<16>({shard}.data()+{physical+lead}+j));')
        tail = count-lead-bulk
        if tail:
            lines.append(f' for(int j=0;j<{tail};++j) values[{logical+lead+bulk}+j]={shard}.data()[{physical+lead+bulk}+j];')
    return '\n'.join(lines)+'\n'


def write_feedback_sources(directory, feedback):
    """Generate vector copies from static layouts, never placement coordinates."""
    root = directory / 'src/kernels'
    controller = root / 'rollout_controller'
    n = feedback['elements']
    (controller/'rollout_config.h').write_text(f'#pragma once\n#define ROLLOUT_ELEMENTS {n}\n')
    (controller/'rollout_seeds.h').write_text('#pragma once\nalignas(32) static const int8 rollout_seeds['
        + str(3*n) + '] = {' + ','.join(map(str, feedback['seeds'])) + '};\n'
        + 'static const int rollout_seed_schedule[10] = {'
        + ','.join(map(str, feedback['seed_schedule'])) + '};\n')
    if feedback['mode'] != 'closed-loop':
        diagnostic = root/'rollout_diagnostic'
        diagnostic.mkdir(exist_ok=True)
        header = '#pragma once\n#include <adf.h>\n'
        code = '#include "rollout_diagnostic.h"\n#include <aie_api/aie.hpp>\n#include <aie_api/aie_adf.hpp>\n'
        if feedback['has_source']:
            header += """class rollout_source {
  int iteration = 0;
public:
  void run(output_stream<int8>* forward);
  static void registerKernelClass() { REGISTER_FUNCTION(rollout_source::run); }
};
"""
            code += f'alignas(32) static const int8 frames[{10*n}] = {{' + ','.join(map(str,feedback['frames'])) + '};\n'
            code += f'void rollout_source::run(output_stream<int8>* forward) {{ for(int i=0;i<{n};i+=16) writeincr(forward,aie::load_v<16>(frames+iteration*{n}+i)); ++iteration; }}\n'
        header += """class rollout_sink {
public:
  void run(input_stream<int8>* prediction);
  static void registerKernelClass() { REGISTER_FUNCTION(rollout_sink::run); }
};
"""
        code += f'void rollout_sink::run(input_stream<int8>* prediction) {{ for(int i=0;i<{n};i+=16) {{ auto value=readincr_v<16>(prediction); (void)value; }} }}\n'
        (diagnostic/'rollout_diagnostic.h').write_text(header)
        (diagnostic/'rollout_diagnostic.cpp').write_text(code)
    if feedback['direct']:
        return
    target = root/'rollout_adapters'
    target.mkdir(exist_ok=True)
    header = '#pragma once\n#include <adf.h>\nusing namespace adf;\n'
    source = '#include "rollout_adapters.h"\n#include <aie_api/aie.hpp>\n#include <aie_api/aie_adf.hpp>\n'
    for i, p in enumerate(feedback['scatter_inputs']):
        name = f'rollout_scatter_{i}'
        buffered = feedback['scatter_output'] == 'buffer'
        signature = 'input_buffer<int8>& frame, ' + ('output_buffer<int8>& shard' if buffered else 'output_stream<int8>* shard')
        header += f'class {name} {{ public: void run({signature}); static void registerKernelClass() {{ REGISTER_FUNCTION({name}::run); }} }};\n'
        source += f'void {name}::run({signature}) {{\n' + scatter_body(p['mapping'], buffered) + '}\n'
    args = ', '.join(f'input_buffer<int8>& shard{i}' for i in range(len(feedback['outputs'])))
    signature = args + ', output_stream<int8>* frame'
    header += f'class rollout_gather {{ public: void run({signature}); static void registerKernelClass() {{ REGISTER_FUNCTION(rollout_gather::run); }} }};\n'
    source += f'void rollout_gather::run({signature}) {{\n alignas(32) int8 values[{n}];\n'
    for i,p in enumerate(feedback['outputs']):
        source += gather_body(p['mapping'], f'shard{i}')
    source += f' for(int i=0;i<{n};i+=16) writeincr(frame,aie::load_v<16>(values+i));\n}}\n'
    (target/'rollout_adapters.h').write_text(header)
    (target/'rollout_adapters.cpp').write_text(source)
