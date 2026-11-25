"""Opt-in, single-port feedback boundary for the first rollout compile gate."""
from .simulation import IOPortLayout
from .aie_types import AIEDataType


def feedback_context(ctx):
    config = ctx.aie_config.get('Feedback')
    if config is None:
        return None
    if config.get('HistoryTokens') != 3 or int(ctx.aie_config['Iterations']) != 10:
        raise ValueError('Feedback milestone 1 requires HistoryTokens=3 and Iterations=10')
    ports = ctx.ir.physical.plan['io_ports']
    inputs = [p for p in ports if p['direction'] == 'input']
    outputs = [p for p in ports if p['direction'] == 'output']
    if len(inputs) != 1 or len(outputs) != 1:
        raise ValueError('Feedback milestone 1 requires one physical input and output port')
    layouts = [IOPortLayout(p['port'], p['tensor'], p['staging'], AIEDataType.from_dict(p['dtype']))
               for p in (inputs[0], outputs[0])]
    for p in layouts:
        if (p.port != 0 or p.dtype.width != 8 or not p.dtype.signed or p.dtype.frac != 4
                or p.numpy_boundary_shape != (4, 32) or p.numpy_tile_shape != (4, 32)
                or any(p.logical_origin) or p.transfer_bytes != 128):
            raise ValueError('Feedback milestone 1 requires full unpadded [4,32] int8 / 2^-4 ports')
    seeds = config.get('SeedCodes')
    if (not isinstance(seeds, list) or len(seeds) != 384
            or any(type(v) is not int or not -128 <= v <= 127 for v in seeds)):
        raise ValueError('Feedback requires 384 signed int8 SeedCodes (three [4,32] frames)')
    return {'history_tokens': 3, 'elements': 128, 'seeds': seeds}
