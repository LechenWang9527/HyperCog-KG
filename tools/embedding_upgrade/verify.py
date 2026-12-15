"""Recheck validation artifacts, leave-one-seed-out and graph isolation."""
import json
from pathlib import Path
import hashlib
import numpy as np
from .data import RUN, ROOT, GRAPH, dictionary, roster
from .evaluate import Validation, METRICS
from .train import graph


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def main():
    v=Validation()
    g=graph()
    s=json.loads((RUN/'summary.json').read_text(encoding='utf-8'))
    chosen=s['selected']
    final={}
    for arm in ('uniform',chosen):
        d=RUN/arm
        for seed in (42,43,44):
            with np.load(d/f'seed{seed}/embeddings.npz',allow_pickle=False) as z:
                np.testing.assert_array_equal(z['entity_ids'],g.entity_rows)
        with np.load(d/'ensemble_valid.npz',allow_pickle=False) as z:
            np.testing.assert_array_equal(z['uids'],v.uids)
            np.testing.assert_array_equal(z['top20'],v.rank(z['scores']))
            calculated=v.metric(z['top20'])
            np.testing.assert_array_equal(calculated,z['metrics'])
            for i,m in enumerate(METRICS):
                np.testing.assert_allclose(calculated[:,i].mean(),
                    (s['uniform'] if arm=='uniform' else s['new'])[m],rtol=0,atol=1e-14)
            final[arm]=z['scores']

    train,valid=roster()
    eid=dictionary('entities.dict')
    trained_uid_ids={eid[f'uid{u}'] for u in train}
    all_student={i for key,i in eid.items() if key.startswith('uid')}
    assert set(g.entity_rows)&all_student==trained_uid_ids
    assert not set(g.entity_rows)&{eid[f'uid{u}'] for u in valid}
    leaveout={}
    for i,seed in enumerate((42,43,44)):
        keep=[j for j in range(3) if j!=i]
        metrics=v.metric(v.rank(final[chosen][keep]))
        same=v.metric(v.rank(final['uniform'][keep]))
        frozen=v.metric(v.rank(v.old_scores[keep]))
        leaveout[str(seed)]={'means':dict(zip(METRICS,metrics.mean(0).tolist())),
                             'vs_same_seeds_frozen':v.compare(metrics,frozen),
                             'vs_same_seeds_uniform':v.compare(metrics,same)}
    result={'validated':True,'train_graph_sha256':sha(GRAPH/'triples.txt'),
        'opt_train_student_count':len(trained_uid_ids),'valid_count':len(v.uids),
        'duplicate_top20':any(len(set(x))!=20 for x in v.rank(final[chosen])),
        'left_one_seed_out':leaveout}
    with (RUN/'verification.json').open('x',encoding='utf-8') as f:
        json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':
    main()

