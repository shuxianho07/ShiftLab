import numpy as np
from inputs import synth as main_synth,image_data,digest,HIGH
from gate import run as base_run,infer2
from axisgate import axis
SEEDS=range(340,352)
SYN=HIGH+['hidden','dense','noise','pairs','loudhidden','weakhidden']
ALL=SYN+['image']
METHODS=['light','always','r19','cf','axis']
def run(arm,s,tr):return axis(s,tr) if arm=='axis' else base_run(arm,s,tr)
def synth(p,s):
    if p not in ['loudhidden','weakhidden']:return main_synth(p,s)
    (x,_,v,_,meta),tests=main_synth('lin',s)
    def mat(k):
        w=np.random.default_rng([k,s]).normal(size=(16,6))
        return w*np.sqrt(3)/np.linalg.norm(w,axis=0)
    W=mat(19);U=mat(20002)
    def labels(a,k):
        l=a@W;h=np.tanh(2*a@U)
        if p=='loudhidden':b=np.tanh(2*l)+.7*h;sd=.35
        else:b=l.copy();b[:,3]=np.tanh(2*l[:,3])+.35*h[:,3];sd=.15
        return b+np.random.default_rng([19001,s,k]).normal(0,sd,b.shape)
    y=labels(x,0);mu=y.mean(0);sig=y.std(0)
    return (x,(y-mu)/sig,v,(labels(v,1)-mu)/sig,meta),{k:(a,(labels(a,2)-mu)/sig) for k,(a,_) in tests.items()}
