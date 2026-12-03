"""Workspace-local array reads. Mixed student members are read by allowed row spans."""
from pathlib import Path
import json
import zipfile

import numpy as np

from tools.independent_cognitive_simulators.data import read_rows, _indices_to_ranges

ROOT=Path(__file__).resolve().parents[2]
RUN=ROOT/'runs/embedding_upgrade_20261124'
SEM=ROOT/'runs/semantic_fpkc_20261113'
SOURCE=ROOT/'runs/cogeer_cms_fpkc_20261102'
GRAPH=SEM/'graphs/control'
ROSTER=ROOT/'runs/pkc_step_set_20261029/student_split.json'


def roster():
    p=json.loads(ROSTER.read_text(encoding='utf-8-sig'))
    train,valid=p['train'],p['valid']
    if len(set(train))!=367 or len(set(valid))!=92 or set(train)&set(valid) or (set(train)|set(valid))&set(p['test']):
        raise ValueError('Invalid official split')
    return train,valid


def mixed_rows(path, ids, member=None):
    """Parse the header once, then materialize requested rows only."""
    ids=np.asarray(ids,dtype=int)
    if len(np.unique(ids))!=len(ids):
        raise ValueError('Duplicate authorized array indices')

    def read(stream):
        ver=np.lib.format.read_magic(stream)
        parser=np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0
        shape,fort,dt=parser(stream)
        if fort or dt.hasobject or np.any(ids<0) or np.any(ids>=shape[0]):
            raise ValueError('Unsupported or out-of-bounds array row selection')
        start=stream.tell()
        step=int(np.prod(shape[1:]))*dt.itemsize
        parts={}
        for a,b in _indices_to_ranges(ids):
            stream.seek(start+a*step)
            chunk=np.frombuffer(stream.read((b-a)*step),dtype=dt).reshape((b-a,*shape[1:]))
            parts.update(zip(range(a,b),chunk))
        return np.stack([parts[i] for i in ids])

    if member:
        with zipfile.ZipFile(path) as archive,archive.open(member+'.npy','r') as stream:
            return read(stream)
    with path.open('rb') as stream:
        return read(stream)


def dictionary(name):
    return {value:int(i) for i,value in (x.split('\t') for x in
                    (GRAPH/name).read_text(encoding='utf-8').splitlines())}


def model_arrays(seed,entity_rows):
    p=SEM/f'embeddings_full/control/seed{seed}'
    return mixed_rows(p/'entity_embedding.npy',entity_rows),np.load(p/'relation_embedding.npy',allow_pickle=False)


def history(train,valid):
    path=SOURCE/'original_steps.npz'
    ordered=sorted(train+valid)
    pos=sorted({k for uid in ordered for k in (uid,uid+1)})
    offsets=read_rows(path,_indices_to_ranges(pos),('offsets',))['offsets']
    lookup=dict(zip(pos,offsets))
    cuts=read_rows(path,_indices_to_ranges(ordered),('cut_steps',))['cut_steps']
    ranges=[(lookup[u],lookup[u]+c) for u,c in zip(ordered,cuts)]
    values=read_rows(path,ranges,('tags','responses'))
    ts=values['tags']; ys=values['responses']
    cursor=0; n={}; s={}; correct=total=0
    train_set=set(train)
    for u,c in zip(ordered,cuts):
        t,y=ts[cursor:cursor+c],ys[cursor:cursor+c]
        cursor+=c
        n[u]=t.sum(0)
        s[u]=np.einsum('ij,i->j',t,y)
        if u in train_set:
            total+=len(y)
            correct+=int(y.sum())
    if total!=309998:
        raise RuntimeError(f'Unexpected train prefix length: {total}')
    den=np.stack([n[u] for u in train]).sum(0).astype(float)
    num=np.stack([s[u] for u in train]).sum(0)
    mean=correct/total
    df=np.divide(num,den,out=np.full(112,mean),where=den>0)
    return np.stack([n[u] for u in valid]),np.stack([s[u] for u in valid]),mean,df

