"""Frozen recommendation chain on the 92 authorized validation prefixes."""
import time
import numpy as np

from tools.cogeer_acc.cogeer_acc import evaluate as acc
from .data import ROOT, SEM, SOURCE, dictionary, history, mixed_rows, roster

METRICS=('ACC@10','ACC@20','RPA@10','RPA@20')
PREFIX='all_three_seeds__control_P_G_content'


def average_ranks(score):
    ranks=np.empty(score.shape,float)
    for i,row in enumerate(score):
        order=np.argsort(-row,kind='stable')
        sorted_=row[order]
        edges=np.r_[0,np.flatnonzero(np.diff(sorted_)!=0)+1,len(row)]
        for a,b in zip(edges,edges[1:]):
            ranks[i,order[a:b]]=(a+b-1)/2
    return ranks


class Validation:
    def __init__(self):
        train,valid=roster()
        self.uids=np.asarray(valid)
        p=SEM/'stability/valid/results.npz'
        with np.load(p,allow_pickle=False) as z:
            np.testing.assert_array_equal(z['uids'],valid)
            self.pool=z['pool']; self.g_rank=average_ranks(np.round(z['G_content'],12))
            self.priority=z['sameq_priority']; self.classes=z['Q_class']
            self.old_scores=z['control_P_L1_scores']
            self.old_top=z[PREFIX+'_Top20']
            self.old_stats=np.stack([z[PREFIX+'_'+m] for m in METRICS],axis=1)
            idx=z['rpa_reference_indices']
        r=ROOT/'runs/po_seen_comparison_20261103/reference.npz'
        np.testing.assert_array_equal(mixed_rows(r,idx,'uids'),valid)
        self.j=mixed_rows(r,idx,'J_seen')
        self.m=mixed_rows(SOURCE/'baseline_rasch/vectors.npy',valid)
        self.p=mixed_rows(SEM/'vectors/control.npy',valid)
        fr=mixed_rows(SOURCE/'forgetting_prefix.npz',valid,'EFR')[:,self.pool]
        self.q=np.loadtxt(ROOT/'data/processed/kg4ex_algebra/Q.csv',delimiter=',',dtype=np.uint8)
        self.n,self.s,self.mean,self.df=history(train,valid)
        eid,rid=dictionary('entities.dict'),dictionary('relations.dict')
        self.items=np.array([eid[f'ex{i}'] for i in self.pool])
        self.kc=np.array([eid[f'kc{i}'] for i in range(112)])
        self.rec=rid['rec']
        rows=lambda pre,mat: np.array([[rid[f'{pre}{round(float(v),2)}'] for v in a] for a in mat])
        self.ml_id=rows('mlkc',self.m)
        self.pk_id=rows('pkc',self.p)
        self.fr_id=rows('exfr',fr)
        self.draws=np.random.default_rng(20261124).integers(0,len(valid),size=(10000,len(valid)))
        np.testing.assert_array_equal(self.rank(self.old_scores),self.old_top)
        np.testing.assert_allclose(self.metric(self.old_top),self.old_stats,atol=1e-13,rtol=0)

    def rank(self,scores):
        rank=np.argsort(np.argsort(-scores,axis=-1,kind='stable'),axis=-1,kind='stable')
        ids=np.broadcast_to(self.pool,rank.shape)
        coarse=np.lexsort((ids,rank,rank+self.g_rank),axis=-1)
        r=np.argsort(coarse,axis=-1)
        avg=r.mean(0)
        fused=np.lexsort((np.broadcast_to(self.pool,avg.shape),avg,np.median(r,axis=0)),axis=-1)
        values=[]
        for u,order in enumerate(fused):
            strict=np.argsort(order)
            members={}
            for c in np.unique(self.classes[order[:20]]):
                group=np.flatnonzero(self.classes==c)
                find=np.lexsort((self.pool[group],strict[group],-self.priority[u,group]))
                members[c]=iter(self.pool[group[find]])
            values.append([next(members[self.classes[old]]) for old in order[:20]])
        return np.array(values)

    def metric(self,picks):
        a=[acc(self.q,self.n,self.s,self.mean,self.m,picks,k,df_k=self.df) for k in (10,20)]
        j=[self.j[np.arange(len(self.j))[:,None],picks[:,:k]].mean(1) for k in (10,20)]
        return np.stack(a+j,axis=1)

    def compare(self,plus,minus):
        x=plus-minus
        ci=np.quantile(x[self.draws].mean(1),[.025,.975],axis=0)
        return {m:{'delta':float(x[:,i].mean()),'ci95':ci[:,i].tolist()}
                for i,m in enumerate(METRICS)}

    def scores(self,e,r,index):
        started=time.monotonic()
        candidates=e[index[self.items]]
        kc=e[index[self.kc]]
        rec=r[self.rec]
        block=32
        s=np.empty((len(self.uids),len(self.pool)),float)
        for u in range(len(self.uids)):
            first=(kc+r[self.ml_id[u]])+rec
            second=(kc+r[self.pk_id[u]])+rec
            for i in range(0,len(self.pool),block):
                sl=slice(i,i+block)
                ex=candidates[sl]
                out=[]
                for q in (first,second):
                    diff=q[:,None,:]-ex[None,:,:]
                    np.abs(diff,out=diff)
                    out.append((12-diff.sum(-1,dtype=float)).sum(0))
                s[u,sl]=(out[0]+out[1])/len(kc)
            ef=np.abs(((candidates+r[self.fr_id[u]])+rec)-candidates).sum(1,dtype=float)
            s[u]+=12-ef
        return s,time.monotonic()-started

