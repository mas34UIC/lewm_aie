"""Stage B wire protocol: one token per command, save-after / restore-before."""
import numpy as np
from .reference import SharedPrefixAttention
from experiments.kv_cache.reference import window_reference

MAX_VERSION = (2**31-1)//4

def command(op, version=0):
    if op in ('step','reset'):
        if version != 0: raise ValueError('step/reset have no version')
        return int(op=='reset')
    if op not in ('save','restore') or type(version) is not int or not 1<=version<=MAX_VERSION:
        raise ValueError('invalid prefix command/version')
    return 4*version + (2 if op=='save' else 3)


def replay(bias, qkv, controls):
    if qkv.dtype!=np.int8 or qkv.shape!=(10,4,3072): raise ValueError('ten int8 QKV frames required')
    if controls.dtype!=np.int32 or controls.shape!=(10,4,2): raise ValueError('ten int32 controls required')
    engine=SharedPrefixAttention(bias); history={}; saved=None; outputs=[];labels=[]
    for row,frame in zip(qkv,controls):
        if not np.all(frame==frame[:1]): raise ValueError('all lanes require identical command')
        group,word=map(int,frame[0]);op=word&3;version=word>>2
        if group not in (0,1) or word<0 or (word>1 and (op not in (2,3) or version==0)):
            raise ValueError('invalid control')
        if word==1: engine.reset(group);history[group]=[]
        if op==3:
            engine.restore_prefix(group,version);history[group]=[x.copy() for x in saved]
        result=engine.step(row,group=group)
        history[group].append(row.copy())
        if op==2:
            engine.save_prefix(group,version);saved=[x.copy() for x in history[group]]
        oracle=window_reference(np.stack(history[group],axis=1),bias)[-1]
        for field in ('scores','probabilities','values'):
            np.testing.assert_array_equal(getattr(result,field),getattr(oracle,field))
        outputs.append(result.values)
        labels.append(dict(group=group,command=word,operation=('reset' if word==1 else 'step') if word<=1 else ('save_after' if op==2 else 'restore_before'),version=version,valid_keys=result.valid_keys))
    return np.stack(outputs),labels
