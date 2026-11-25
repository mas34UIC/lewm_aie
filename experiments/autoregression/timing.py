"""Fixed-size rollout observations; controller streams need not emit TLAST."""
from aie4ml.simulation import read_aiesim_output


def completion_times(path, elements=128, iterations=10):
    if elements <= 0 or iterations <= 0:
        raise ValueError('Frame size and iteration count must be positive')
    times = []
    count = 0
    previous = None
    for time, values, _ in read_aiesim_output(path):
        if not values:
            continue
        if time is None:
            raise ValueError(f'{path}: data without an AIE timestamp')
        if previous is not None and time < previous:
            raise ValueError(f'{path}: nonmonotonic AIE timestamps')
        previous = time
        count += len(values)
        while count >= elements:
            times.append(time)
            count -= elements
    if count or len(times) != iterations:
        raise ValueError(f'{path}: expected {iterations} complete {elements}-element frames; '
                         f'got {len(times)} frames and {count} trailing elements')
    return times
