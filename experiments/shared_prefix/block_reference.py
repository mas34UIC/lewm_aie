"""Stage C prerecorded block schedules and independent expanded-prefill oracle."""
import numpy as np
from experiments.cached_block.reference import stimulus as base_stimulus, parameters, BlockReference, sequence
from .protocol import command

# Zero-based shared invocation -> independent invocation correspondence.
PAIR_MAP=[0,1,2,3,4,7,8,9,2,3]

def fixture(workload):
    bias,base=base_stimulus('performance')
    def feeds(indices,schedule):
        result={k:v[indices].copy() for k,v in base.items() if k!='control'}
        result['control']=np.array([[c]*4 for c in schedule],dtype=np.int32)
        return result
    # All conditioning as well as latent inputs are common for each prefix token.
    for name in base:
        if name!='control':base[name][:2]=base[name][:2,:1]
    if workload=='equivalence':
        shared=feeds([0,1,2,3,4,5,6,7,2,3],[(0,1),(0,6),(0,7),(0,0),(0,0),(1,7),(1,0),(1,0),(0,7),(0,0)])
        ordinary=feeds([0,1,2,3,4,0,1,5,6,7],[(0,1),(0,0),(0,0),(0,0),(0,0),(1,1),(1,0),(1,0),(1,0),(1,0)])
        return parameters(),bias,{'independent':ordinary,'shared':shared}
    if workload=='replacement':
        for name in base:
            if name!='control':base[name][3:5]=base[name][3:5,:1]
        schedule=[(0,1),(0,6),(1,7),(0,1),(0,10),(1,0),(0,11),(0,0),(1,11),(1,0)]
    elif workload=='performance':schedule=[(0,1),(0,6),(0,7)]+[(0,0)]*7
    else:raise ValueError('unknown workload')
    return parameters(),bias,{'shared':feeds(list(range(10)),schedule)}


def independent_replay(params,bias,feeds):
    """Expand restores into ordinary block prefill; no snapshot API used."""
    engine=BlockReference(params,bias);histories={};prefix=None;rows=[]
    for i in range(10):
        row={k:v[i].copy() for k,v in feeds.items()}
        group,word=map(int,row['control'][0]);op=word&3
        if op==3:
            histories[group]=[]
            for j,token in enumerate(prefix):
                token={k:v.copy() for k,v in token.items()}
                token['control']=np.array([[group,int(j==0)]]*4,dtype=np.int32)
                engine.step(token);histories[group].append(token)
        if word==1:histories[group]=[]
        row['control']=np.array([[group,int(word==1)]]*4,dtype=np.int32)
        rows.append(engine.step(row));histories[group].append(row)
        if op==2:
            if len(histories[group])!=2:raise ValueError('prefix must contain two tokens')
            prefix=[{k:v.copy() for k,v in token.items()} for token in histories[group]]
    return {key:np.stack([r[key] for r in rows]) for key in rows[0]}


def references(params,bias,cases, *, output_params=None):
    results={}
    for name,feeds in cases.items():
        actual=sequence(feeds,params,bias,shared_prefix=name=='shared')
        expected=independent_replay(params,bias,feeds)
        if output_params is not None:
            from experiments.predictor_output.reference import sequence as head_sequence
            actual.update(head_sequence(actual['layer_output'],output_params))
            expected.update(head_sequence(expected['layer_output'],output_params))
        for key in actual:np.testing.assert_array_equal(actual[key],expected[key])
        results[name]=actual
    if 'independent' in results:
        for key in results['shared']:
            np.testing.assert_array_equal(results['shared'][key],results['independent'][key][PAIR_MAP])
    return results
