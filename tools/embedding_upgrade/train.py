"""Prefix-graph-only TransE continuation and recommendation-query alignment."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import time
import numpy as np
from .data import GRAPH, dictionary, model_arrays, roster


def sigmoid(x):
    return np.exp(-np.logaddexp(0.,-x))


def gradients(e,r,h,rel,t,neg,weight,mode,has_negative=None):
    """Official L1 score, detached adversarial probabilities and frequency weighting."""
    pos=e[h]+r[rel]-e[t]
    ns=h[:,None] if mode=='tail' else neg
    nt=neg if mode=='tail' else t[:,None]
    x=e[ns]+r[rel,None]-e[nt]
    sd=12-np.abs(x).sum(2)
    pd=12-np.abs(pos).sum(1)
    prob=np.exp(sd-sd.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    w=weight/(2*weight.sum())
    negative_weight=w if has_negative is None else w*has_negative
    loss=np.dot(w,np.logaddexp(0,-pd))+np.dot(negative_weight,(prob*np.logaddexp(0,sd)).sum(1))
    up=np.sign(pos)*(w*sigmoid(-pd))[:,None]
    np.sign(x,out=x)
    x*=(-negative_weight[:,None]*prob*sigmoid(sd))[:,:,None]
    dx=x.sum(1)
    ge=np.zeros_like(e); gr=np.zeros_like(r)
    np.add.at(ge,h,up)
    np.add.at(ge,t,-up)
    np.add.at(gr,rel,up+dx)
    if mode=='head':
        np.add.at(ge,neg.ravel(),x.reshape(-1,e.shape[1]))
        np.add.at(ge,t,-dx)
    else:
        np.add.at(ge,h,dx)
        np.add.at(ge,neg.ravel(),-x.reshape(-1,e.shape[1]))
    return float(loss),ge,gr


@dataclass
class SampledGraph:
    triples: np.ndarray
    entity_rows: np.ndarray
    index: np.ndarray
    weights: np.ndarray
    typed: list
    type_code: np.ndarray
    truth_head: dict
    truth_tail: dict
    rec_rows: np.ndarray
    other_rows: np.ndarray
    rec: int
    kc: np.ndarray
    ex: np.ndarray
    ex_position: np.ndarray
    ml: np.ndarray
    pk: np.ndarray
    fr: np.ndarray


def graph():
    train,_=roster()
    allowed_students={f'uid{u}' for u in train}
    eid,rid=dictionary('entities.dict'),dictionary('relations.dict')
    allowed={key:value for key,value in eid.items() if not key.startswith('uid') or key in allowed_students}
    entity_rows=np.asarray(sorted(allowed.values()))
    index=np.full(len(eid),-1)
    index[entity_rows]=np.arange(len(entity_rows))
    lookup={key:int(index[i]) for key,i in allowed.items()}
    codes=np.empty(len(entity_rows),int)
    for key,i in lookup.items():
        codes[i]=2 if key.startswith('uid') else (1 if key.startswith('kc') else 0)
    ml=np.full((len(entity_rows),112),-1,np.int16)
    pk=np.full_like(ml,-1)
    fr=np.full((len(entity_rows),1084),-1,np.int16)
    triples=[]
    with (GRAPH/'triples.txt').open(encoding='utf-8') as source:
        for line in source:
            h,r,t=line.rstrip('\r\n').split('\t')
            if h not in lookup or t not in lookup:
                raise RuntimeError('Training graph contains a held-out entity')
            hi,ri,ti=lookup[h],rid[r],lookup[t]
            if r.startswith('mlkc'):
                ml[ti,int(h[2:])]=ri
            elif r.startswith('pkc'):
                pk[ti,int(h[2:])]=ri
            elif r.startswith('exfr'):
                fr[ti,int(h[2:])]=ri
            triples.append((hi,ri,ti))
    if len(triples)!=483706:
        raise RuntimeError('Unexpected train graph count')
    th=defaultdict(set); tt=defaultdict(set)
    for h,r,t in triples:
        th[r,t].add(h); tt[h,r].add(t)
    head_freq=Counter((h,r) for h,r,t in triples)
    tail_freq=Counter((r,t) for h,r,t in triples)
    w=np.array([1/np.sqrt(head_freq[h,r]+tail_freq[r,t]+6) for h,r,t in triples],np.float32)
    triples=np.asarray(triples)
    rec=rid['rec']
    rec_rows=np.flatnonzero(triples[:,1]==rec)
    other=np.flatnonzero(triples[:,1]!=rec)
    if len(rec_rows)!=3670:
        raise RuntimeError('Unexpected fixed number of training rec edges')
    str_students=[lookup[u] for u in allowed_students]
    for arr in (ml,pk,fr):
        if np.any(arr[str_students]<0):
            raise RuntimeError('Training prefix graph has incomplete learner relation states')
    kc=np.array([lookup[f'kc{k}'] for k in range(112)])
    ex=np.array([lookup[f'ex{k}'] for k in range(1084)])
    ex_position=np.full(len(entity_rows),-1)
    ex_position[ex]=np.arange(1084)
    return SampledGraph(triples,entity_rows,index,w,
                        [np.flatnonzero(codes==i) for i in range(3)],codes,th,tt,
                        rec_rows,other,rec,kc,ex,ex_position,ml,pk,fr)


def negatives(g,h,rel,t,mode,rng,typed):
    choose=np.empty((len(h),16),int)
    mask=np.ones(len(h),dtype=bool)
    endpoint=h if mode=='head' else t
    for i in range(len(h)):
        candidates=g.typed[g.type_code[endpoint[i]]] if typed else None
        truth=g.truth_head[rel[i],t[i]] if mode=='head' else g.truth_tail[h[i],rel[i]]
        if candidates is not None and all(x in truth for x in candidates):
            # Every typed endpoint is already positive. Keep the observed
            # positive gradient and exclude this row from the negative term.
            choose[i]=endpoint[i]
            mask[i]=False
            continue
        have=0
        while have<choose.shape[1]:
            sample=rng.integers(0,len(g.entity_rows) if candidates is None else len(candidates),size=32)
            if candidates is not None:
                sample=candidates[sample]
            valid=np.array([j for j in sample if j not in truth])[:choose.shape[1]-have]
            choose[i,have:have+len(valid)]=valid
            have+=len(valid)
    return choose,mask


def add_alignment(g,e,r,ge,gr,positive,users,rng):
    """Pairwise contrast on the native L1 query using only train rec positives."""
    neg=[]
    for p,u in zip(positive,users):
        known=g.truth_head[g.rec,u]
        while True:
            x=g.ex[rng.integers(len(g.ex))]
            if x not in known:
                neg.append(x)
                break
    neg=np.asarray(neg)
    k=rng.choice(112,16,replace=False)
    kc=g.kc[k]
    lr=g.ml[users[:,None],k]
    pr=g.pk[users[:,None],k]
    aq=e[kc][None]+r[lr]+r[g.rec]
    bq=e[kc][None]+r[pr]+r[g.rec]
    parts=[]
    for items in (positive,neg):
        a=aq-e[items,None]
        b=bq-e[items,None]
        fr=g.fr[users,g.ex_position[items]]
        z=r[fr]+r[g.rec]
        score=-(np.abs(a).sum((1,2))+np.abs(b).sum((1,2)))/len(k)-np.abs(z).sum(1)
        parts.append((items,a,b,fr,z,score))
    diff=(parts[1][-1]-parts[0][-1])/3.
    d=.10*sigmoid(diff)/(3*len(diff))
    for sign,(ids,a,b,fr,z,_) in zip((-1,1),parts):
        coef=d*sign
        da=-np.sign(a)*(coef/len(k))[:,None,None]
        db=-np.sign(b)*(coef/len(k))[:,None,None]
        dz=-np.sign(z)*coef[:,None]
        np.add.at(ge,kc,(da+db).sum(0))
        np.add.at(ge,ids,-(da+db).sum(1))
        np.add.at(gr,lr.ravel(),da.reshape(-1,e.shape[1]))
        np.add.at(gr,pr.ravel(),db.reshape(-1,e.shape[1]))
        np.add.at(gr,fr,dz)
        gr[g.rec]+=(da+db).sum((0,1))+dz.sum(0)
    return float(np.logaddexp(0,diff).mean())


def adam(p,g,m,v,step):
    m*=.9; m+=.1*g
    v*=.999; v+=.001*g*g
    p-=np.float32(.0001/(1-.9**step))*m/(np.sqrt(v/(1-.999**step))+1e-8)


def train(g,seed,method):
    start=time.monotonic()
    e,r=model_arrays(seed,g.entity_rows)
    em,ev=np.zeros_like(e),np.zeros_like(e)
    rm,rv=np.zeros_like(r),np.zeros_like(r)
    batch,nrng,qrng=[np.random.default_rng(s) for s in np.random.SeedSequence([seed,20261124]).spawn(3)]
    loss=[]; align=[]; off=0; total=0; saturated=0
    for step in range(1,257):
        row=np.r_[batch.choice(g.rec_rows,16,replace=False),batch.choice(g.other_rows,48,replace=False)]
        h,rel,t=g.triples[row].T
        mode='head' if step%2 else 'tail'
        neg,ok=negatives(g,h,rel,t,mode,nrng,typed=method!='uniform')
        off+=np.sum((g.type_code[neg]!=g.type_code[h if mode=='head' else t,None])&ok[:,None])
        total+=16*int(ok.sum())
        saturated+=len(ok)-int(ok.sum())
        score,ge,gr=gradients(e,r,h,rel,t,neg,g.weights[row],mode,has_negative=ok)
        loss.append(score)
        if method=='aligned':
            align.append(add_alignment(g,e,r,ge,gr,h[:16],t[:16],qrng))
        adam(e,ge,em,ev,step); adam(r,gr,rm,rv,step)
    if not np.all(np.isfinite(e)) or not np.all(np.isfinite(r)):
        raise RuntimeError('Nonfinite trained weights')
    return e,r,{'train_seconds':time.monotonic()-start,'updates':256,'negatives':int(total),
                'off_type_negatives':int(off),'off_type_rate':float(off/total),
                'positive_rows_without_legal_negative':saturated,
                'mean_base_loss':float(np.mean(loss)),'mean_query_loss':float(np.mean(align)) if align else None}

