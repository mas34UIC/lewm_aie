"""Workload labels and output completion timing (not feedback latency)."""
import numpy as np
from aie4ml.report import _parse_timing, _pipeline, _output_elements_per_inference


def summarize(completions, controls):
    times=np.asarray(completions,dtype=float)
    if times.shape!=(len(controls),): raise ValueError('completion count must match stimulus')
    if np.any(np.diff(times)<0): raise ValueError('nonmonotonic completions')
    history={}
    rows=[]
    for i,frame in enumerate(controls):
        group,reset=map(int,frame[0])
        old=0 if reset else history[group]
        valid=old+1
        history[group]=min(valid,2)
        rows.append(dict(invocation=i+1,group=group,reset=reset,valid=valid,
                         complete_ns=float(times[i]),interval_ns=None if i==0 else float(times[i]-times[i-1])))
    intervals=[row['interval_ns'] for previous,row in zip(rows,rows[1:])
               if previous['valid']==row['valid']==3 and previous['group']==row['group'] and not row['reset']]
    return rows,intervals


def report_workload(project,controls,workload):
    sizes=_output_elements_per_inference(_pipeline(project))
    if not sizes: raise ValueError('no output port metadata')
    per_port=[_parse_timing(project/'aiesimulator_output/data'/f'y_p{port}.txt',size) for port,size in sorted(sizes.items())]
    if any(len(t)!=len(controls) for t in per_port): raise ValueError('unexpected output frame count')
    # Complete means all four candidate outputs have arrived.
    rows,intervals=summarize(np.max(per_port,axis=0),controls)
    print('Invocation group reset keys completion_ns interval_ns')
    for r in rows:
        print(r['invocation'],r['group'],r['reset'],r['valid'],r['complete_ns'],r['interval_ns'])
    if workload=='performance':
        print(f'Full-history output spacing: n={len(intervals)}, mean={np.mean(intervals):.3f} ns, min={min(intervals):.3f} ns, max={max(intervals):.3f} ns')
        print('Prerecorded-input throughput; not autoregressive feedback latency.')
    else:
        print('Mixed state regression: intervals are not a sustained-decode measurement.')
